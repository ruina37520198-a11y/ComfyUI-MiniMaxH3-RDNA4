"""Shared AMD ROCm / Windows WDDM VRAM guards for ComfyUI custom nodes.

Solves two real-world 16 GB AMD Radeon RX 9070 / 32 GB RAM bottlenecks without touching
ComfyUI core files, using cross-extension sentinel attributes so sibling RDNA 4 extensions
(`ComfyUI-MiniMaxH3-RDNA4`, `ComfyUI-QwenImage21-RDNA4`, `comfyui_rdna_anima`) never
double-patch or double-subtract VRAM in any import order:

1. `RAMPressureCache.ram_release` cyclic-VRAM leak guard + `pre_load_models_gpu` orphan guard:
   When 32 GB system RAM gets tight during Stage 2 model loads, ComfyUI's default
   `RAMPressureCache.ram_release()` deletes large text-encoder entries (e.g. `Qwen3-VL-32B`
   / `Qwen3-VL-8B`) without calling `gc.collect()` or `soft_empty_cache()`. Because
   `comfy.ops._combined_linear` (`q/k/v` + `gate/up`) holds Python reference cycles, up to
   6.84 GiB of live GPU tensors stay leaked on the GPU, starving downstream DiT loads.
   Running `gc.collect()` + `cleanup_models()` + `soft_empty_cache()` right after cache
   eviction (and as a zero-overhead safety belt before `load_models_gpu`) reclaims 100% of
   leaked cyclic tensors while preserving system RAM eviction.

2. Windows ROCm Dynamic WDDM Reserve (`extra_reserved_memory` compensation):
   Unlike NVIDIA CUDA's `cudaMemGetInfo()`, AMD ROCm's `hipMemGetInfo()` on Windows WDDM
   does NOT subtract VRAM dedicated to other running desktop/3D/AI applications (e.g. Unity,
   Blender, local LLMs). ComfyUI therefore assumes all 16 GiB are free and overflows Windows
   WDDM's ~14.5 GiB dedicated GDDR6 budget, demoting active tensors to PCIe GTT and slowing
   inference 8x-10x (e.g. 63.5 s/it vs 8.08 s/it). Reading Windows PDH GPU Adapter/Process
   counters (<0.2 ms, zero subprocesses, strictly filtered to the active discrete GPU LUID)
   adds only the excess background VRAM above the normal ~0.55 GiB desktop baseline to
   `comfy.model_management.extra_reserved_memory()` — and drops straight back to +0.00 GiB
   automatically once background apps close (no ComfyUI restart required).

Shared live opt-out environment variables:
  - `RDNA_VRAM_DISABLE_DYNAMIC_RESERVE=1` : Disables Windows ROCm dynamic WDDM reserve live.
  - `RDNA_VRAM_DISABLE_RAM_CACHE_GC=1`    : Disables `RAMPressureCache` cyclic-VRAM GC guard live.
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import logging
import os
import re
import sys
import threading
import time
from typing import Any

import torch

_GIB = float(1024 ** 3)
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})
_PID_LUID_RE = re.compile(r"^pid_(\d+)_(luid_.+)$", re.IGNORECASE)
_WDDM_DESKTOP_BASELINE_BYTES = int(0.55 * _GIB)
_WDDM_RESERVE_TTL_SEC = 0.5
_INSTALL_LOCK = threading.Lock()


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _ENV_TRUE


def _owners_active(shared_disable_env: str, owners: set[tuple[str, str]]) -> bool:
    if _env_flag(shared_disable_env):
        return False
    if not owners:
        return True
    return any((not _env_flag(g_env)) and (not _env_flag(f_env)) for g_env, f_env in owners)


class _WindowsPdhVramReader:
    """Zero-subprocess Windows PDH reader (~0.2 ms warm) for active GPU adapter/self bytes."""

    _PDH_FMT_LARGE = 0x00000400
    _PDH_MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._failed = False
        self._pdh: Any = None
        self._query: Any = None
        self._c_adapter_ded: Any = None
        self._c_proc_ded: Any = None
        self._item_cls: Any = None
        self._last_luid: str | None = None
        atexit.register(self.close)

    def _init_locked(self) -> bool:
        if self._initialized:
            return not self._failed
        self._initialized = True
        if sys.platform != "win32":
            self._failed = True
            return False
        try:
            from ctypes import wintypes

            pdh = ctypes.WinDLL("pdh")
            hquery = ctypes.c_void_p
            hcounter = ctypes.c_void_p
            pdh_status = ctypes.c_uint32

            pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(hquery)]
            pdh.PdhOpenQueryW.restype = pdh_status
            pdh.PdhAddEnglishCounterW.argtypes = [hquery, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(hcounter)]
            pdh.PdhAddEnglishCounterW.restype = pdh_status
            pdh.PdhCollectQueryData.argtypes = [hquery]
            pdh.PdhCollectQueryData.restype = pdh_status
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                hcounter,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = pdh_status
            pdh.PdhCloseQuery.argtypes = [hquery]
            pdh.PdhCloseQuery.restype = pdh_status

            class _PdhFmtVal(ctypes.Structure):
                class _U(ctypes.Union):
                    _fields_ = [
                        ("longValue", ctypes.c_long),
                        ("doubleValue", ctypes.c_double),
                        ("largeValue", ctypes.c_int64),
                    ]

                _fields_ = [("CStatus", wintypes.DWORD), ("u", _U)]

            class _PdhFmtItemW(ctypes.Structure):
                _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _PdhFmtVal)]

            q = hquery()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
                self._failed = True
                return False

            c_ad = hcounter()
            c_pd = hcounter()
            rc1 = pdh.PdhAddEnglishCounterW(q, r"\GPU Adapter Memory(*)\Dedicated Usage", None, ctypes.byref(c_ad))
            rc2 = pdh.PdhAddEnglishCounterW(q, r"\GPU Process Memory(*)\Dedicated Usage", None, ctypes.byref(c_pd))
            if rc1 != 0 or rc2 != 0:
                pdh.PdhCloseQuery(q)
                self._failed = True
                return False

            pdh.PdhCollectQueryData(q)
            self._pdh = pdh
            self._query = q
            self._c_adapter_ded = c_ad
            self._c_proc_ded = c_pd
            self._item_cls = _PdhFmtItemW
            return True
        except Exception:
            self._failed = True
            return False

    def _read_counter_locked(self, counter: Any) -> list[tuple[str, int]]:
        from ctypes import wintypes

        buf_size = wintypes.DWORD(0)
        item_count = wintypes.DWORD(0)
        rc = self._pdh.PdhGetFormattedCounterArrayW(
            counter, self._PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if rc not in (0, self._PDH_MORE_DATA) or buf_size.value == 0:
            return []
        buf = ctypes.create_string_buffer(buf_size.value)
        rc = self._pdh.PdhGetFormattedCounterArrayW(
            counter, self._PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
        )
        if rc != 0:
            return []
        arr = ctypes.cast(buf, ctypes.POINTER(self._item_cls))
        out: list[tuple[str, int]] = []
        for i in range(item_count.value):
            if arr[i].FmtValue.CStatus == 0 and arr[i].szName:
                val = int(arr[i].FmtValue.u.largeValue)
                if val >= 0:
                    out.append((str(arr[i].szName), val))
        return out

    def sample_other_dedicated_bytes(self, self_pid: int | None = None) -> int | None:
        """Return dedicated VRAM bytes held by OTHER processes on the active GPU LUID."""
        pid = os.getpid() if self_pid is None else int(self_pid)
        with self._lock:
            if not self._init_locked():
                return None
            try:
                if self._pdh.PdhCollectQueryData(self._query) != 0:
                    return None
                ad_items = self._read_counter_locked(self._c_adapter_ded)
                pd_items = self._read_counter_locked(self._c_proc_ded)
            except Exception:
                return None

        adapter_by_luid: dict[str, int] = {name.lower(): val for name, val in ad_items}
        self_by_luid: dict[str, int] = {}
        for name, val in pd_items:
            m = _PID_LUID_RE.match(name)
            if m and int(m.group(1)) == pid:
                luid = m.group(2).lower()
                self_by_luid[luid] = self_by_luid.get(luid, 0) + val

        target_luid: str | None = None
        best_self = 0
        for luid in adapter_by_luid:
            my_val = self_by_luid.get(luid, 0)
            if my_val > best_self:
                best_self = my_val
                target_luid = luid
        if target_luid is None and self._last_luid and self._last_luid in adapter_by_luid:
            target_luid = self._last_luid
        if target_luid is None and adapter_by_luid:
            target_luid = max(adapter_by_luid.items(), key=lambda kv: kv[1])[0]
        if target_luid is None:
            return None
        self._last_luid = target_luid

        adapter_b = int(adapter_by_luid.get(target_luid, 0))
        self_b = int(self_by_luid.get(target_luid, 0))
        return max(0, adapter_b - self_b)

    def close(self) -> None:
        with self._lock:
            if self._pdh is not None and self._query is not None:
                try:
                    self._pdh.PdhCloseQuery(self._query)
                except Exception:
                    pass
                self._query = None


_PDH_READER: _WindowsPdhVramReader | None = None


def _get_pdh_reader() -> _WindowsPdhVramReader:
    global _PDH_READER
    if _PDH_READER is None:
        _PDH_READER = _WindowsPdhVramReader()
    return _PDH_READER


def _reclaim_evicted_gpu_cycles(mm: Any, log_tag: str, reason: str) -> float:
    """Break Python ref cycles (e.g. comfy.ops._combined_linear) and empty HIP allocator cache."""
    before_b = 0
    cuda_ready = False
    try:
        cuda_ready = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
        if cuda_ready:
            before_b = int(torch.cuda.memory_allocated())
    except Exception:
        cuda_ready = False

    gc.collect()
    if mm is not None:
        cm = getattr(mm, "cleanup_models", None)
        if callable(cm):
            try:
                cm()
            except Exception:
                pass
        se = getattr(mm, "soft_empty_cache", None)
        if callable(se):
            try:
                se()
            except Exception:
                pass

    freed_gb = 0.0
    if cuda_ready:
        try:
            after_b = int(torch.cuda.memory_allocated())
            freed_gb = max(0.0, (before_b - after_b) / _GIB)
            if freed_gb >= 0.06:
                logging.info(
                    "[%s] Reclaimed %.2f GiB cyclic GPU tensors after %s",
                    log_tag,
                    freed_gb,
                    reason,
                )
        except Exception:
            pass
    return freed_gb


def get_active_wddm_extra_reserve_gib(mm: Any) -> float:
    """Query live dynamic WDDM reserve extra GiB from whichever extension owns the hook."""
    fn = getattr(mm, "extra_reserved_memory", None)
    getter = getattr(fn, "_rdna_get_wddm_extra_bytes", None)
    if callable(getter):
        try:
            return round(max(0, int(getter())) / _GIB, 2)
        except Exception:
            return 0.0
    return 0.0


def install_wddm_vram_guards(
    mm: Any,
    *,
    log_tag: str,
    global_disable_env: str,
    disable_wddm_env: str,
    disable_ram_gc_env: str,
    comfy_caching_mod: Any = None,
    pdh_reader: Any = None,
) -> dict[str, bool]:
    """Idempotently install (or register onto) shared RDNA 4 VRAM leak & WDDM reserve guards.

    Returns a dict with booleans `ram_cache_gc_guard`, `orphan_vram_guard`, `wddm_dynamic_reserve`.
    Safe to call from multiple sibling extensions in any import order with zero double-patching.
    """
    status = {
        "ram_cache_gc_guard": False,
        "orphan_vram_guard": False,
        "wddm_dynamic_reserve": False,
    }
    if mm is None:
        return status

    with _INSTALL_LOCK:
        # 1) RAMPressureCache.ram_release cyclic-VRAM leak guard
        caching_mod = comfy_caching_mod
        if caching_mod is None:
            try:
                import comfy_execution.caching as caching_mod  # type: ignore
            except Exception:
                caching_mod = None
        rpc_cls = getattr(caching_mod, "RAMPressureCache", None) if caching_mod is not None else None
        if rpc_cls is not None:
            cur_rel = getattr(rpc_cls, "ram_release", None)
            if callable(cur_rel):
                if getattr(cur_rel, "_rdna_ram_release_patched", False):
                    owners = getattr(cur_rel, "_rdna_ram_gc_owners", None)
                    if isinstance(owners, set):
                        owners.add((global_disable_env, disable_ram_gc_env))
                    status["ram_cache_gc_guard"] = True
                else:
                    orig_release = cur_rel
                    ram_gc_owners: set[tuple[str, str]] = {(global_disable_env, disable_ram_gc_env)}

                    def _wrapped_ram_release(cache_self, *args, **kwargs):
                        freed = orig_release(cache_self, *args, **kwargs)
                        if freed and _owners_active("RDNA_VRAM_DISABLE_RAM_CACHE_GC", ram_gc_owners):
                            _reclaim_evicted_gpu_cycles(mm, log_tag, "RAMPressureCache.ram_release")
                        return freed

                    _wrapped_ram_release.__name__ = getattr(orig_release, "__name__", "ram_release")
                    _wrapped_ram_release._rdna_ram_release_patched = True  # type: ignore[attr-defined]
                    _wrapped_ram_release._rdna_ram_gc_owners = ram_gc_owners  # type: ignore[attr-defined]
                    rpc_cls.ram_release = _wrapped_ram_release
                    status["ram_cache_gc_guard"] = True

        # 2) Windows ROCm Dynamic WDDM Reserve (`extra_reserved_memory`)
        orig_extra = getattr(mm, "extra_reserved_memory", None)
        if callable(orig_extra):
            if getattr(orig_extra, "_rdna_wddm_reserve_patched", False):
                owners = getattr(orig_extra, "_rdna_wddm_owners", None)
                if isinstance(owners, set):
                    owners.add((global_disable_env, disable_wddm_env))
                status["wddm_dynamic_reserve"] = True
            elif sys.platform == "win32" and getattr(getattr(torch, "version", None), "hip", None) is not None:
                reader = pdh_reader if pdh_reader is not None else _get_pdh_reader()
                cache_lock = threading.Lock()
                cache_state: dict[str, Any] = {"ts": 0.0, "bytes": 0, "last_logged_gb": -1.0}
                wddm_owners: set[tuple[str, str]] = {(global_disable_env, disable_wddm_env)}

                def _invalidate_wddm_cache() -> None:
                    with cache_lock:
                        cache_state["ts"] = 0.0

                def _get_wddm_extra_bytes() -> int:
                    if sys.platform != "win32" or getattr(getattr(torch, "version", None), "hip", None) is None:
                        return 0
                    if not _owners_active("RDNA_VRAM_DISABLE_DYNAMIC_RESERVE", wddm_owners):
                        return 0
                    now = time.monotonic()
                    with cache_lock:
                        if cache_state["ts"] > 0.0 and (now - cache_state["ts"]) < _WDDM_RESERVE_TTL_SEC:
                            return int(cache_state["bytes"])
                    excess_b = 0
                    try:
                        other_b = reader.sample_other_dedicated_bytes()
                        if other_b is not None:
                            excess_b = max(0, int(other_b) - _WDDM_DESKTOP_BASELINE_BYTES)
                    except Exception:
                        excess_b = 0
                    with cache_lock:
                        cache_state["ts"] = time.monotonic()
                        cache_state["bytes"] = excess_b
                    return excess_b

                def _wrapped_extra_reserved_memory():
                    base = orig_extra()
                    excess = _get_wddm_extra_bytes()
                    if excess > 0:
                        excess_gb = excess / _GIB
                        if excess_gb >= 0.25 and abs(excess_gb - cache_state["last_logged_gb"]) >= 0.35:
                            cache_state["last_logged_gb"] = excess_gb
                            logging.info(
                                "[%s] Dynamic WDDM reserve: +%.2f GiB for background GPU apps (effective reserve=%.2f GiB)",
                                log_tag,
                                excess_gb,
                                (base + excess) / _GIB,
                            )
                        return base + excess
                    if cache_state["last_logged_gb"] >= 0.25:
                        cache_state["last_logged_gb"] = 0.0
                        logging.info(
                            "[%s] Dynamic WDDM reserve cleared (effective reserve=%.2f GiB)",
                            log_tag,
                            base / _GIB,
                        )
                    return base

                _wrapped_extra_reserved_memory.__name__ = getattr(orig_extra, "__name__", "extra_reserved_memory")
                _wrapped_extra_reserved_memory._rdna_wddm_reserve_patched = True  # type: ignore[attr-defined]
                _wrapped_extra_reserved_memory._rdna_wddm_owners = wddm_owners  # type: ignore[attr-defined]
                _wrapped_extra_reserved_memory._rdna_invalidate_wddm_cache = _invalidate_wddm_cache  # type: ignore[attr-defined]
                _wrapped_extra_reserved_memory._rdna_get_wddm_extra_bytes = _get_wddm_extra_bytes  # type: ignore[attr-defined]
                mm.extra_reserved_memory = _wrapped_extra_reserved_memory
                status["wddm_dynamic_reserve"] = True

        # 3) Secondary safety belt before load_models_gpu: invalidate WDDM cache & reclaim
        #    orphaned cyclic GPU tensors before ComfyUI computes `current_free_mem`.
        orig_load = getattr(mm, "load_models_gpu", None)
        if callable(orig_load):
            if getattr(orig_load, "_rdna_orphan_vram_guard_patched", False):
                owners = getattr(orig_load, "_rdna_orphan_gc_owners", None)
                if isinstance(owners, set):
                    owners.add((global_disable_env, disable_ram_gc_env))
                status["orphan_vram_guard"] = True
            else:
                orphan_owners: set[tuple[str, str]] = {(global_disable_env, disable_ram_gc_env)}

                def _wrapped_load_models_gpu(models, *args, **kwargs):
                    inv = getattr(getattr(mm, "extra_reserved_memory", None), "_rdna_invalidate_wddm_cache", None)
                    if callable(inv):
                        inv()
                    if models and _owners_active("RDNA_VRAM_DISABLE_RAM_CACHE_GC", orphan_owners):
                        try:
                            if torch.cuda.is_available() and torch.cuda.is_initialized():
                                tracked_b = 0
                                for lm in list(getattr(mm, "current_loaded_models", ())):
                                    try:
                                        if hasattr(lm, "is_dead") and lm.is_dead():
                                            continue
                                        if hasattr(lm, "model_loaded_memory"):
                                            tracked_b += int(lm.model_loaded_memory() or 0)
                                    except Exception:
                                        continue
                                alloc_b = int(torch.cuda.memory_allocated())
                                orphan_limit = (256 * 1024 * 1024) if tracked_b == 0 else (tracked_b + 512 * 1024 * 1024)
                                if alloc_b > orphan_limit:
                                    _reclaim_evicted_gpu_cycles(mm, log_tag, "pre_load_models_gpu")
                        except Exception:
                            pass
                    return orig_load(models, *args, **kwargs)

                _wrapped_load_models_gpu.__name__ = getattr(orig_load, "__name__", "load_models_gpu")
                _wrapped_load_models_gpu._rdna_orphan_vram_guard_patched = True  # type: ignore[attr-defined]
                _wrapped_load_models_gpu._rdna_orphan_gc_owners = orphan_owners  # type: ignore[attr-defined]
                mm.load_models_gpu = _wrapped_load_models_gpu
                status["orphan_vram_guard"] = True

    return status

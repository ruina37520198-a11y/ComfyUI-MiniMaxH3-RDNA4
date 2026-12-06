#!/usr/bin/env python3
"""Pure-CPU unit test suite for ComfyUI-MiniMaxH3-RDNA4 (zero GPU touched).

Verifies:
1. `RAMPressureCache.ram_release` cyclic-VRAM leak guard (`_combined_linear` reference cycle).
2. `pre_load_models_gpu` secondary orphan-tensor guard (empty, partial, and healthy fast-path).
3. Windows ROCm Dynamic WDDM Reserve (`extra_reserved_memory` compensation, TTL cache,
   cache invalidation, NVIDIA non-double-subtraction, Linux no-op, live env opt-outs).
4. Cross-extension coexistence (zero double-patching & zero double-subtraction when installed
   alongside sibling RDNA 4 nodes in either import order, plus dual-owner live disable logic).
5. `MiniMaxH3RDNA4Status` diagnostic node payload contract.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path
from unittest import mock

_GIB = 1024 ** 3


def _load_module_by_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None, f"Failed to load spec for {file_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _CyclicCombinedLinear:
    def __init__(self) -> None:
        self.linears: list[_CyclicSubLinear] = []


class _CyclicSubLinear:
    def __init__(self, combined: _CyclicCombinedLinear) -> None:
        self._combined_linear = combined
        combined.linears.append(self)


def _run_all_suites_in_worker() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    import torch

    assert not torch.cuda.is_initialized(), "HIP/CUDA context must stay uninitialized!"

    guard_mod = _load_module_by_path("minimax_test_wddm_guard", repo_root / "wddm_vram_guard.py")

    call_log: list[str] = []

    class FakeLoadedModel:
        def __init__(self, size_b: int) -> None:
            self._size_b = size_b

        def is_dead(self) -> bool:
            return False

        def model_loaded_memory(self) -> int:
            return self._size_b

    class FakeMM:
        def __init__(self) -> None:
            self.current_loaded_models: list[FakeLoadedModel] = []

        def extra_reserved_memory(self) -> int:
            return int(4.0 * _GIB)

        def load_models_gpu(self, models, *args, **kwargs):
            call_log.append("orig_load_models_gpu")
            return "loaded"

        def cleanup_models(self) -> None:
            call_log.append("cleanup_models")

        def soft_empty_cache(self, force: bool = False) -> None:
            call_log.append("soft_empty_cache")

    class FakeCachingMod:
        class RAMPressureCache:
            def __init__(self) -> None:
                self.cache: dict[str, object] = {}

            def ram_release(self, target, free_active=False, min_entry_size=0):
                if not self.cache or target <= 0:
                    return 0
                key = next(iter(self.cache))
                del self.cache[key]
                call_log.append(f"orig_ram_release:{key}")
                return int(target)

    class FakePdhReader:
        def __init__(self, other_b: int | None) -> None:
            self.other_b = other_b
            self.calls = 0

        def sample_other_dedicated_bytes(self, self_pid=None):
            self.calls += 1
            return self.other_b

    # ------------------------------------------------------------------
    # Suite 1: RAMPressureCache.ram_release cyclic-VRAM leak reclamation
    # ------------------------------------------------------------------
    mm = FakeMM()
    caching_mod = FakeCachingMod()
    reader = FakePdhReader(int(3.02 * _GIB))
    with mock.patch.object(sys, "platform", "win32"), \
         mock.patch.object(torch.version, "hip", "7.2.1"):
        st = guard_mod.install_wddm_vram_guards(
            mm,
            log_tag="ComfyUI-MiniMaxH3-RDNA4",
            global_disable_env="MINIMAX_H3_RDNA4_DISABLE",
            disable_wddm_env="MINIMAX_H3_RDNA4_DISABLE_WDDM_GUARD",
            disable_ram_gc_env="MINIMAX_H3_RDNA4_DISABLE_RAM_CACHE_GC",
            comfy_caching_mod=caching_mod,
            pdh_reader=reader,
        )
    assert st == {
        "ram_cache_gc_guard": True,
        "orphan_vram_guard": True,
        "wddm_dynamic_reserve": True,
    }, st

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Prove raw cycle survives plain del without GC
        c0 = _CyclicCombinedLinear()
        s0 = _CyclicSubLinear(c0)
        wr0 = weakref.ref(s0)
        del c0, s0
        assert wr0() is not None
        gc.collect()
        assert wr0() is None

        # Evict via hooked RAMPressureCache.ram_release -> cycle dies immediately!
        cache = caching_mod.RAMPressureCache()
        c1 = _CyclicCombinedLinear()
        s1 = _CyclicSubLinear(c1)
        wr1 = weakref.ref(s1)
        cache.cache["qwen3vl_32b"] = (c1, s1)
        del c1, s1

        call_log.clear()
        freed = cache.ram_release(10 * _GIB, free_active=True)
        assert freed == 10 * _GIB
        assert wr1() is None, "RAMPressureCache hook failed to break _combined_linear cycle!"
        assert "cleanup_models" in call_log and "soft_empty_cache" in call_log, call_log

        # No-op eviction (freed=0) does not spam GC/soft_empty_cache
        call_log.clear()
        assert cache.ram_release(0) == 0
        assert "soft_empty_cache" not in call_log, call_log

        # Live disable via MINIMAX_H3_RDNA4_DISABLE_RAM_CACHE_GC=1
        c_dis = _CyclicCombinedLinear()
        s_dis = _CyclicSubLinear(c_dis)
        wr_dis = weakref.ref(s_dis)
        cache.cache["disabled_case"] = (c_dis, s_dis)
        del c_dis, s_dis
        call_log.clear()
        with mock.patch.dict(os.environ, {"MINIMAX_H3_RDNA4_DISABLE_RAM_CACHE_GC": "1"}):
            assert cache.ram_release(10 * _GIB) == 10 * _GIB
            assert "soft_empty_cache" not in call_log
            assert wr_dis() is not None
        gc.collect()
        assert wr_dis() is None
    finally:
        if gc_was_enabled:
            gc.enable()
    print("[PASS] Suite 1: RAMPressureCache.ram_release cyclic-VRAM leak guard & live opt-out")

    # ------------------------------------------------------------------
    # Suite 2: pre_load_models_gpu secondary orphan-tensor guard & fast path
    # ------------------------------------------------------------------
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        # 2a: Empty tracked models + 6.84 GiB orphan cycle -> reclaimed before orig_load_models_gpu
        mm.current_loaded_models.clear()
        c2 = _CyclicCombinedLinear()
        s2 = _CyclicSubLinear(c2)
        wr2 = weakref.ref(s2)
        del c2, s2

        def _alloc_empty(dev=None):
            return int(6.84 * _GIB) if wr2() is not None else 0

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
             mock.patch.object(torch.cuda, "memory_allocated", side_effect=_alloc_empty):
            call_log.clear()
            assert mm.load_models_gpu(["dit"]) == "loaded"
            assert wr2() is None
            assert call_log.index("soft_empty_cache") < call_log.index("orig_load_models_gpu"), call_log

        # 2b: Partial 0.3 GiB tracked model + 6.84 GiB orphan -> reclaimed!
        mm.current_loaded_models = [FakeLoadedModel(int(0.3 * _GIB))]
        c3 = _CyclicCombinedLinear()
        s3 = _CyclicSubLinear(c3)
        wr3 = weakref.ref(s3)
        del c3, s3

        def _alloc_partial(dev=None):
            return int(0.3 * _GIB) + (int(6.84 * _GIB) if wr3() is not None else 0)

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
             mock.patch.object(torch.cuda, "memory_allocated", side_effect=_alloc_partial):
            call_log.clear()
            mm.load_models_gpu(["dit"])
            assert wr3() is None
            assert call_log.index("soft_empty_cache") < call_log.index("orig_load_models_gpu"), call_log

        # 2c: Healthy 6.0 GiB tracked model with 6.1 GiB allocated -> zero-overhead fast path
        mm.current_loaded_models = [FakeLoadedModel(int(6.0 * _GIB))]
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
             mock.patch.object(torch.cuda, "memory_allocated", return_value=int(6.1 * _GIB)):
            call_log.clear()
            mm.load_models_gpu(["vae"])
            assert "soft_empty_cache" not in call_log, call_log
    finally:
        if gc_was_enabled:
            gc.enable()
    print("[PASS] Suite 2: pre_load_models_gpu secondary orphan-tensor guard & fast path")

    # ------------------------------------------------------------------
    # Suite 3: Windows ROCm Dynamic WDDM Reserve + TTL + non-Windows/NVIDIA safety
    # ------------------------------------------------------------------
    with mock.patch.object(sys, "platform", "win32"), \
         mock.patch.object(torch.version, "hip", "7.2.1"):
        # Background app 3.02 GiB -> 4.00 + (3.02 - 0.55) = 6.47 GiB, TTL cached
        mm.extra_reserved_memory._rdna_invalidate_wddm_cache()
        reader.other_b = int(3.02 * _GIB)
        reader.calls = 0
        r1 = mm.extra_reserved_memory() / _GIB
        r2 = mm.extra_reserved_memory() / _GIB
        assert abs(r1 - 6.47) < 0.02 and abs(r2 - 6.47) < 0.02, (r1, r2)
        assert reader.calls == 1, f"Expected 1 cached PDH sample, got {reader.calls}"
        assert abs(guard_mod.get_active_wddm_extra_reserve_gib(mm) - 2.47) < 0.02

        # Cache invalidation via load_models_gpu picks up closed background app -> 4.00 GiB!
        reader.other_b = int(0.45 * _GIB)
        mm.load_models_gpu([])
        r_clean = mm.extra_reserved_memory() / _GIB
        assert abs(r_clean - 4.00) < 0.01, r_clean
        assert reader.calls == 2

        # Live opt-outs: shared & repo-specific
        reader.other_b = int(4.00 * _GIB)
        mm.extra_reserved_memory._rdna_invalidate_wddm_cache()
        with mock.patch.dict(os.environ, {"RDNA_VRAM_DISABLE_DYNAMIC_RESERVE": "1"}):
            assert abs(mm.extra_reserved_memory() / _GIB - 4.00) < 0.01
        with mock.patch.dict(os.environ, {"MINIMAX_H3_RDNA4_DISABLE_WDDM_GUARD": "1"}):
            assert abs(mm.extra_reserved_memory() / _GIB - 4.00) < 0.01

    # NVIDIA CUDA (hip=None) and Linux -> never double-subtracts!
    reader.other_b = int(4.00 * _GIB)
    mm.extra_reserved_memory._rdna_invalidate_wddm_cache()
    with mock.patch.object(sys, "platform", "win32"), \
         mock.patch.object(torch.version, "hip", None):
        assert abs(mm.extra_reserved_memory() / _GIB - 4.00) < 0.01
    with mock.patch.object(sys, "platform", "linux"), \
         mock.patch.object(torch.version, "hip", "7.2.1"):
        assert abs(mm.extra_reserved_memory() / _GIB - 4.00) < 0.01
    print("[PASS] Suite 3: Windows ROCm Dynamic WDDM Reserve, TTL, invalidation & NVIDIA/Linux gates")

    # ------------------------------------------------------------------
    # Suite 4: Cross-extension coexistence (zero double-patch, dual-owner live disable)
    # ------------------------------------------------------------------
    wrapped_ram = caching_mod.RAMPressureCache.ram_release
    wrapped_resv = mm.extra_reserved_memory
    wrapped_load = mm.load_models_gpu
    with mock.patch.object(sys, "platform", "win32"), \
         mock.patch.object(torch.version, "hip", "7.2.1"):
        st2 = guard_mod.install_wddm_vram_guards(
            mm,
            log_tag="ComfyUI-QwenImage21-RDNA4",
            global_disable_env="QWEN21_RDNA4_DISABLE",
            disable_wddm_env="QWEN21_RDNA4_DISABLE_WDDM_GUARD",
            disable_ram_gc_env="QWEN21_RDNA4_DISABLE_RAM_CACHE_GC",
            comfy_caching_mod=caching_mod,
            pdh_reader=reader,
        )
        assert st2 == {
            "ram_cache_gc_guard": True,
            "orphan_vram_guard": True,
            "wddm_dynamic_reserve": True,
        }
        assert caching_mod.RAMPressureCache.ram_release is wrapped_ram
        assert mm.extra_reserved_memory is wrapped_resv
        assert mm.load_models_gpu is wrapped_load

        # Verify ZERO double-subtraction AND dual-owner live disable!
        reader.other_b = int(3.02 * _GIB)
        mm.extra_reserved_memory._rdna_invalidate_wddm_cache()
        assert abs(mm.extra_reserved_memory() / _GIB - 6.47) < 0.02

        # Disabling ONLY MiniMax keeps Qwen21's WDDM guard alive!
        with mock.patch.dict(os.environ, {"MINIMAX_H3_RDNA4_DISABLE": "1"}):
            assert abs(mm.extra_reserved_memory() / _GIB - 6.47) < 0.02

        # Disabling BOTH (or shared RDNA_VRAM_DISABLE_DYNAMIC_RESERVE=1) disables cleanly!
        with mock.patch.dict(os.environ, {"MINIMAX_H3_RDNA4_DISABLE": "1", "QWEN21_RDNA4_DISABLE": "1"}):
            assert abs(mm.extra_reserved_memory() / _GIB - 4.00) < 0.01
    print("[PASS] Suite 4: Cross-extension coexistence (zero double-patch & dual-owner live disable)")

    # ------------------------------------------------------------------
    # Suite 5: MiniMaxH3RDNA4Status node payload contract
    # ------------------------------------------------------------------
    pkg_name = "minimax_rdna4_status_test_pkg"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(repo_root)]
    sys.modules[pkg_name] = pkg_mod
    sys.modules[f"{pkg_name}.wddm_vram_guard"] = guard_mod
    hooks_mod = _load_module_by_path(f"{pkg_name}.rdna4_hooks", repo_root / "rdna4_hooks.py")
    nodes_mod = _load_module_by_path(f"{pkg_name}.nodes", repo_root / "nodes.py")

    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = mm
    with mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.model_management": mm}), \
         mock.patch.object(torch.cuda, "is_available", return_value=False):
        status_out = nodes_mod.MiniMaxH3RDNA4Status().inspect()
    payload = json.loads(status_out[0])
    assert "ram_cache_gc_guard" in payload and "wddm_dynamic_reserve" in payload
    assert "effective_reserved_vram_gib" in payload and "wddm_dynamic_reserve_extra_gib" in payload
    assert hooks_mod.get_hook_state()["activation_scale"] == 0.60
    print("[PASS] Suite 5: MiniMaxH3RDNA4Status node & hook state contract")

    assert not torch.cuda.is_initialized(), "HIP/CUDA context was unexpectedly initialized!"
    print("\nALL 5 PURE-CPU MINIMAX H3 RDNA 4 SUITES PASSED (0 GPU USED)!")


def test_run_isolated_cpu_suite() -> None:
    """Pytest-safe entrypoint that runs all suites in a clean CPU-masked subprocess."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MINIMAX_H3_RDNA4_", "QWEN21_RDNA4_", "RDNA_VRAM_"))
    }
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    env["MINIMAX_TEST_WORKER"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--_isolated-cpu-worker"],
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated pure-CPU test suite failed with exit code {proc.returncode}"


def _is_verified_isolated_worker() -> bool:
    return (
        "--_isolated-cpu-worker" in sys.argv
        and os.environ.get("MINIMAX_TEST_WORKER") == "1"
        and os.environ.get("HIP_VISIBLE_DEVICES") == "-1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("ROCR_VISIBLE_DEVICES") == "-1"
    )


if __name__ == "__main__":
    if _is_verified_isolated_worker():
        sys.argv = [a for a in sys.argv if a != "--_isolated-cpu-worker"]
        _run_all_suites_in_worker()
    else:
        test_run_isolated_cpu_suite()

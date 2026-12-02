"""Non-invasive runtime hooks optimizing MiniMax H3 FL2VA on AMD RDNA 4 (ROCm / Windows WDDM).

Hooks installed (strictly scoped when running on AMD ROCm with native INT8/W4A8 support):
1. Native HIP W4A8/INT8 execution for MiniMax H3 Qwen3-VL-32B (`MiniMaxQwen3VL` only):
   Stock ComfyUI `sd1_clip` sets `_full_precision_mm = True` and `model_patcher` sets
   `comfy_force_cast_weights = True`, causing every quantized linear layer to dequantize
   to FP32 on every forward pass (~142s T2V, >360s I2V). This class-level wrapper on
   `MiniMaxQwen3VL.forward` (zero per-instance reference cycles):
   - Serializes overlapping forwards per encoder instance via a weak-keyed `RLock`
     (including disabled paths, preventing concurrent flag-restore races with zero ref cycles),
   - Preserves positional and keyword `embeds`/`dtype` arguments via `inspect.signature.bind`,
   - Checks execution device, device-level enabled INT8 formats, and each layer's
     `can_use_quantized_matmul(dev_disabled)` (honoring `_disabled_formats`,
     `_full_precision_mm_config`, `weight_function`, and `bias_function`),
   - Runs hidden states in BF16 when eligible layers are present, and
   - Always restores every original flag in a `finally` block (clean disable & zero leakage
     to unrelated CLIPs, sibling encoders, or `PH3ImageQwen3VL`).

2. MiniMaxH3 single-condition packed-AV activation memory calibration:
   Stock `comfy.sampler_helpers.estimate_memory` probes with `batch_size * 2` even for
   single-condition Turbo runs (`BasicGuider`, CFG=1) and overestimates packed AV activation
   VRAM by ~2x on `MiniMaxH3`. Strictly scoped to `type(inner_model) is MiniMaxH3` (excludes
   `MiniMaxH3Image` and all other architectures) and `len(conds) == 1` (excludes empty dicts
   and multi-condition CFG>1 runs), collapsing the spurious batch=2 probe and scaling by
   `MINIMAX_H3_RDNA4_ACT_SCALE` (default `0.60`).

3. Startup environment controls:
   - `MINIMAX_H3_RDNA4_DISABLE=1`      : Disables all hooks cleanly (checked live as well).
   - `MINIMAX_H3_RDNA4_DISABLE_CLIP=1` : Disables only the Qwen3-VL W4A8 CLIP hook.
   - `MINIMAX_H3_RDNA4_DISABLE_MEM=1`  : Disables only the MiniMaxH3 VRAM calibration hook.
   - `MINIMAX_H3_RDNA4_ACT_SCALE=0.60` : Overrides packed-AV activation scale (clamped 0.35..1.00).
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import threading
import weakref
from dataclasses import dataclass

import torch

_LOCK = threading.Lock()
_ENCODER_LOCKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_FALLBACK_ENCODER_LOCK = threading.RLock()
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})


def _get_encoder_lock(encoder) -> threading.RLock:
    """Return a per-encoder reentrant lock without retaining strong references."""
    with _LOCK:
        try:
            lock = _ENCODER_LOCKS.get(encoder)
            if lock is None:
                lock = threading.RLock()
                _ENCODER_LOCKS[encoder] = lock
            return lock
        except TypeError:
            return _FALLBACK_ENCODER_LOCK


@dataclass(frozen=True)
class HookConfig:
    installed: bool
    enabled: bool
    patch_clip_w4a8: bool
    patch_minimax_mem: bool
    activation_scale: float
    native_int8_formats: tuple[str, ...]
    reason: str


_CONFIG = HookConfig(
    installed=False,
    enabled=False,
    patch_clip_w4a8=True,
    patch_minimax_mem=True,
    activation_scale=0.60,
    native_int8_formats=(),
    reason="not_initialized",
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _ENV_TRUE


def _read_activation_scale() -> float:
    raw = os.environ.get("MINIMAX_H3_RDNA4_ACT_SCALE", "").strip()
    if not raw:
        return 0.60
    try:
        val = float(raw)
    except ValueError:
        logging.warning("[ComfyUI-MiniMaxH3-RDNA4] Invalid MINIMAX_H3_RDNA4_ACT_SCALE=%r; using 0.60", raw)
        return 0.60
    return max(0.35, min(1.00, val))


def get_hook_state() -> dict:
    """Return an immutable snapshot of current hook state (including live env disable)."""
    with _LOCK:
        cfg = _CONFIG
    env_disabled = _env_flag("MINIMAX_H3_RDNA4_DISABLE")
    return {
        "installed": cfg.installed,
        "enabled": cfg.enabled and not env_disabled,
        "patch_clip_w4a8": cfg.patch_clip_w4a8 and not _env_flag("MINIMAX_H3_RDNA4_DISABLE_CLIP"),
        "patch_minimax_mem": cfg.patch_minimax_mem and not _env_flag("MINIMAX_H3_RDNA4_DISABLE_MEM"),
        "activation_scale": cfg.activation_scale,
        "native_int8_formats": list(cfg.native_int8_formats),
        "reason": "disabled_by_env" if env_disabled else cfg.reason,
    }


def _resolve_exec_device(module, input_ids, embeds, mm):
    if isinstance(embeds, torch.Tensor):
        return embeds.device
    if isinstance(input_ids, torch.Tensor):
        return input_ids.device
    for p in module.parameters():
        return p.device
    return mm.get_torch_device()


def _log_wddm_advisory(mm, dev) -> None:
    """Emit a one-time startup advisory for 16 GB AMD GPUs on Windows WDDM."""
    if sys.platform != "win32":
        return
    try:
        from comfy.cli_args import args as comfy_args
        _, total_b = torch.cuda.mem_get_info(dev)
        total_gib = total_b / (1024 ** 3)
        resv = float(getattr(comfy_args, "reserve_vram", 0.0) or 0.0)
        ck_attn = bool(mm.comfy_kitchen_attention_enabled())
        if total_gib <= 16.5:
            tips = []
            if resv < 3.5:
                tips.append(
                    f"--reserve-vram 4.0 (current: {resv:.1f} GB; avoids Windows WDDM ~12.5 GiB GTT spill)"
                )
            if not ck_attn:
                tips.append("--use-ck-attention (enables native RDNA 4 HIP Sage INT8 attention, ~3.2x faster)")
            if tips:
                logging.info(
                    "[ComfyUI-MiniMaxH3-RDNA4] Recommended launch flags for 16 GB RX 9070 on Windows: %s",
                    " | ".join(tips),
                )
    except Exception:
        pass


def install_rdna4_hooks() -> bool:
    """Idempotently install RDNA 4 hooks when running on supported AMD ROCm GPUs."""
    global _CONFIG
    with _LOCK:
        if _CONFIG.installed:
            return not _env_flag("MINIMAX_H3_RDNA4_DISABLE")

        if _env_flag("MINIMAX_H3_RDNA4_DISABLE"):
            _CONFIG = HookConfig(
                installed=False,
                enabled=False,
                patch_clip_w4a8=False,
                patch_minimax_mem=False,
                activation_scale=_read_activation_scale(),
                native_int8_formats=(),
                reason="disabled_by_env",
            )
            logging.info("[ComfyUI-MiniMaxH3-RDNA4] Disabled via MINIMAX_H3_RDNA4_DISABLE=1")
            return False

        if torch.version.hip is None:
            _CONFIG = HookConfig(False, False, False, False, 0.60, (), "non_rocm_backend")
            return False

        if not torch.cuda.is_available():
            _CONFIG = HookConfig(False, False, False, False, 0.60, (), "no_gpu_available")
            return False

        try:
            import comfy.model_base
            import comfy.model_management as mm
            import comfy.ops
            import comfy.sampler_helpers
            import comfy.text_encoders.minimax as minimax_te
        except Exception as exc:
            _CONFIG = HookConfig(False, False, False, False, 0.60, (), f"import_failed:{type(exc).__name__}")
            logging.warning("[ComfyUI-MiniMaxH3-RDNA4] Skipped hook install (%s)", type(exc).__name__)
            return False

        dev = mm.get_torch_device()
        if not mm.supports_int8_compute(dev):
            _CONFIG = HookConfig(False, False, False, False, 0.60, (), "int8_compute_unsupported")
            logging.info("[ComfyUI-MiniMaxH3-RDNA4] Device does not report INT8 compute support; hooks inactive")
            return False

        disabled_q = comfy.ops.get_disabled_quant_formats(dev)
        native_int8_fmts = tuple(sorted({"asym_w4a8_int8", "w6a8_int8", "int8_tensorwise"} - disabled_q))
        if not native_int8_fmts:
            _CONFIG = HookConfig(False, False, False, False, 0.60, (), "no_native_int8_formats")
            return False

        act_scale = _read_activation_scale()
        patch_clip = not _env_flag("MINIMAX_H3_RDNA4_DISABLE_CLIP")
        patch_mem = not _env_flag("MINIMAX_H3_RDNA4_DISABLE_MEM")

        # 1) Class-level scoped wrapper on MiniMaxQwen3VL.forward (zero reference cycles,
        #    per-encoder serialization covering disabled path, respects layer _disabled_formats,
        #    preserves positional/keyword signature, and always restores flags in finally).
        qwen_cls = getattr(minimax_te, "MiniMaxQwen3VL", None)
        if qwen_cls is not None and not getattr(qwen_cls.forward, "_minimax_rdna4_patched", False):
            orig_qwen_forward = qwen_cls.forward
            orig_qwen_sig = inspect.signature(orig_qwen_forward)

            def _scoped_qwen_forward(self, *args, **kwargs):
                if type(self) is not qwen_cls:
                    return orig_qwen_forward(self, *args, **kwargs)

                with _get_encoder_lock(self):
                    snap = get_hook_state()
                    if not (snap["enabled"] and snap["patch_clip_w4a8"]):
                        return orig_qwen_forward(self, *args, **kwargs)

                    bound = orig_qwen_sig.bind(self, *args, **kwargs)
                    input_ids = bound.arguments.get("input_ids", None)
                    embeds = bound.arguments.get("embeds", None)
                    exec_dev = _resolve_exec_device(self, input_ids, embeds, mm)
                    if exec_dev.type != "cuda" or not mm.supports_int8_compute(exec_dev):
                        return orig_qwen_forward(*bound.args, **bound.kwargs)

                    dev_disabled = comfy.ops.get_disabled_quant_formats(exec_dev)
                    allowed_fmts = {"asym_w4a8_int8", "w6a8_int8", "int8_tensorwise"} - dev_disabled
                    if not allowed_fmts:
                        return orig_qwen_forward(*bound.args, **bound.kwargs)

                    saved_flags = []
                    try:
                        for mod in self.modules():
                            if (
                                isinstance(mod, comfy.ops.MixedPrecisionOp)
                                and getattr(mod, "quant_format", None) in allowed_fmts
                                and mod.can_use_quantized_matmul(dev_disabled)
                                and len(getattr(mod, "weight_function", ())) == 0
                                and len(getattr(mod, "bias_function", ())) == 0
                            ):
                                had_force_attr = "comfy_force_cast_weights" in mod.__dict__
                                prev_force = mod.__dict__.get("comfy_force_cast_weights", None)
                                prev_fp = mod._full_precision_mm
                                saved_flags.append((mod, prev_fp, had_force_attr, prev_force))
                                mod._full_precision_mm = False
                                mod.comfy_force_cast_weights = False

                        if saved_flags:
                            if isinstance(embeds, torch.Tensor) and embeds.dtype == torch.float32:
                                bound.arguments["embeds"] = embeds.to(torch.bfloat16)
                            bound.arguments["dtype"] = torch.bfloat16
                            return orig_qwen_forward(*bound.args, **bound.kwargs)
                        return orig_qwen_forward(*bound.args, **bound.kwargs)
                    finally:
                        for mod, prev_fp, had_force_attr, prev_force in saved_flags:
                            mod._full_precision_mm = prev_fp
                            if had_force_attr:
                                mod.comfy_force_cast_weights = prev_force
                            else:
                                mod.__dict__.pop("comfy_force_cast_weights", None)

            _scoped_qwen_forward._minimax_rdna4_patched = True
            qwen_cls.forward = _scoped_qwen_forward

        # 2) Scoped estimate_memory hook strictly for exact MiniMaxH3 single-cond packed-AV runs.
        if not getattr(comfy.sampler_helpers.estimate_memory, "_minimax_rdna4_patched", False):
            orig_estimate_memory = comfy.sampler_helpers.estimate_memory
            minimax_av_cls = comfy.model_base.MiniMaxH3

            def _calibrated_estimate_memory(model, noise_shape, conds):
                mem_req, min_mem_req = orig_estimate_memory(model, noise_shape, conds)
                snap = get_hook_state()
                if not (snap["enabled"] and snap["patch_minimax_mem"]):
                    return mem_req, min_mem_req

                inner_model = getattr(model, "model", None)
                # Exact class check excludes MiniMaxH3Image; len(conds) == 1 excludes empty and CFG>1 runs.
                if type(inner_model) is minimax_av_cls and isinstance(conds, dict) and len(conds) == 1:
                    scale = snap["activation_scale"]
                    base_req = min(mem_req, min_mem_req)
                    calibrated = int(base_req * scale)
                    return calibrated, calibrated
                return mem_req, min_mem_req

            _calibrated_estimate_memory._minimax_rdna4_patched = True
            comfy.sampler_helpers.estimate_memory = _calibrated_estimate_memory

        _CONFIG = HookConfig(
            installed=True,
            enabled=True,
            patch_clip_w4a8=patch_clip,
            patch_minimax_mem=patch_mem,
            activation_scale=act_scale,
            native_int8_formats=native_int8_fmts,
            reason="active",
        )
        logging.info(
            "[ComfyUI-MiniMaxH3-RDNA4] Installed RDNA 4 hooks (formats=%s, activation_scale=%.2f)",
            ",".join(native_int8_fmts),
            act_scale,
        )
        _log_wddm_advisory(mm, dev)
        return True

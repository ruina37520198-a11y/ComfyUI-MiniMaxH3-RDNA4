"""Read-only diagnostic ComfyUI node for inspecting ComfyUI-MiniMaxH3-RDNA4 status."""

from __future__ import annotations

import json
import torch

from .rdna4_hooks import get_hook_state
from .wddm_vram_guard import get_active_wddm_extra_reserve_gib


class MiniMaxH3RDNA4Status:
    """Read-only status node reporting active AMD RDNA 4 hooks, attention backend, and VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status_json",)
    FUNCTION = "inspect"
    CATEGORY = "MiniMax H3/RDNA4"
    DESCRIPTION = (
        "Read-only diagnostic node reporting AMD RDNA 4 MiniMax H3 accelerator status, "
        "active attention backend, reserve-vram setting, and live VRAM headroom. "
        "Configure hooks at startup via MINIMAX_H3_RDNA4_* environment variables."
    )

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")

    def inspect(self):
        info = get_hook_state()
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            info["device"] = torch.cuda.get_device_name(0)
            info["vram_free_gib"] = round(free_b / (1024 ** 3), 2)
            info["vram_total_gib"] = round(total_b / (1024 ** 3), 2)
        try:
            import comfy.ldm.modules.attention as comfy_attn
            info["active_attention"] = getattr(comfy_attn.optimized_attention, "__name__", "unknown")
        except Exception:
            pass
        try:
            import comfy.model_management as mm
            info["effective_reserved_vram_gib"] = round(mm.extra_reserved_memory() / (1024 ** 3), 2)
            info["wddm_dynamic_reserve_extra_gib"] = get_active_wddm_extra_reserve_gib(mm)
        except Exception:
            pass
        try:
            from comfy.cli_args import args as comfy_args
            info["reserve_vram_gb"] = float(getattr(comfy_args, "reserve_vram", 0.0) or 0.0)
        except Exception:
            pass
        return (json.dumps(info, indent=2),)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3RDNA4Status": MiniMaxH3RDNA4Status,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3RDNA4Status": "MiniMax H3 RDNA 4 Status",
}

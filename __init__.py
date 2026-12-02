"""ComfyUI-MiniMaxH3-RDNA4: Native AMD RDNA 4 (RX 9070) Accelerator for MiniMax H3.

Installs cleanly as a standard ComfyUI custom node (`ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-RDNA4`).
Zero edits to ComfyUI core files; remove this folder to revert completely.
"""

from .rdna4_hooks import install_rdna4_hooks
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

install_rdna4_hooks()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

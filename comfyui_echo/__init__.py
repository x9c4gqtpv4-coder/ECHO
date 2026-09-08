"""Public ComfyUI node mappings for ECHO."""

from .nodes import ECHOReferenceMatch
from .edge_node import ECHORefineMask


NODE_CLASS_MAPPINGS = {
    "ECHOReferenceMatch": ECHOReferenceMatch,
    "ECHORefineMask": ECHORefineMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ECHOReferenceMatch": "ECHO Reference Match / 回响·参考追色",
    "ECHORefineMask": "ECHO Refine Mask / 回响·边缘精修（待复核）",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

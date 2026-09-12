"""Public ComfyUI node mappings for ECHO."""

from .nodes import ECHOReferenceMatch
from .edge_node import ECHORefineMask
from .outdoor_node import ECHOOutdoorMatch, ECHOPairedSurface


NODE_CLASS_MAPPINGS = {
    "ECHOReferenceMatch": ECHOReferenceMatch,
    "ECHORefineMask": ECHORefineMask,
    "ECHOOutdoorMatch": ECHOOutdoorMatch,
    "ECHOPairedSurface": ECHOPairedSurface,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ECHOReferenceMatch": "ECHO Reference Match / 回响·参考追色",
    "ECHORefineMask": "ECHO Refine Mask / 回响·边缘精修（待复核）",
    "ECHOOutdoorMatch": "ECHO Outdoor Match / 回响·户外追色（待复核）",
    "ECHOPairedSurface": "ECHO Paired Surface / 回响·同材质配对取样",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

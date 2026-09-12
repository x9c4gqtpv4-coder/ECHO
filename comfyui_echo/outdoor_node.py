"""Explicit outdoor route; old Reference Match workflows retain their pixels."""
from __future__ import annotations

import json
import numpy as np
from PIL import Image

from batch_color.outdoor import OutdoorAnchor, OutdoorRegion, match_outdoor
from .nodes import _image_tensor_to_u8, _mask_tensor_to_u8
from .core import _mask_image


class ECHOPairedSurface:
    CATEGORY = "ECHO / 回响"
    FUNCTION = "pair"
    RETURN_TYPES = ("ECHO_SURFACES",)
    RETURN_NAMES = ("paired_surfaces",)
    DESCRIPTION = (
        "Pair ONE comparable material in source/reference. White masks select samples, "
        "not edit scope. Chain pairs for sky, ground, shade or the same garment. "
        "Do not label unrelated colors as the same surface."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_sample": ("MASK",), "reference_sample": ("MASK",),
            "region": (["background", "person"],),
            "name": ("STRING", {"default": "same_surface"}),
            "confirm_comparable_surface": ("BOOLEAN", {"default": False}),
        }, "optional": {"previous": ("ECHO_SURFACES",)}}

    def pair(self, source_sample, reference_sample, region, name,
             confirm_comparable_surface=False, previous=None):
        if confirm_comparable_surface is not True:
            raise ValueError("Confirm that the two samples represent a comparable surface")
        if region not in {"background", "person"} or not isinstance(name, str) or not name.strip():
            raise ValueError("A surface needs background/person region and a nonempty name")
        if previous is not None and (not isinstance(previous, list) or len(previous) >= 32):
            raise ValueError("Previous surfaces must be an ECHO list with fewer than 32 pairs")
        # The actual image geometry/core membership is checked at render time.
        item = {"region": region, "name": name,
                "source": _mask_tensor_to_u8(source_sample, name="source_sample"),
                "reference": _mask_tensor_to_u8(reference_sample, name="reference_sample")}
        return ([*(previous or []), item],)


class ECHOOutdoorMatch:
    CATEGORY = "ECHO / 回响"
    FUNCTION = "match"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("corrected", "review_report")
    DESCRIPTION = (
        "Opt-in outdoor matching from paired material samples. White background MASK "
        "defines background, its complement the whole person. No studio-mask fallback. "
        "Only regions with paired evidence are changed; garments follow person. "
        "Conflicting samples leave the affected region unchanged. Review required."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": ("IMAGE",), "reference": ("IMAGE",),
            "source_background_mask": ("MASK",), "reference_background_mask": ("MASK",),
            "paired_surfaces": ("ECHO_SURFACES",),
            "strength": ("FLOAT", {"default": .85, "min": 0., "max": 1., "step": .01}),
        }, "optional": {"protect_mask": ("MASK",)}}

    def match(self, source, reference, source_background_mask, reference_background_mask,
              paired_surfaces, strength=.85, protect_mask=None):
        sources = _image_tensor_to_u8(source, name="source")
        references = _image_tensor_to_u8(reference, name="reference")
        batch_size = len(sources)
        if batch_size == 0 or len(references) not in {1, batch_size}:
            raise ValueError("Reference batch must contain 1 or one per source")
        if not isinstance(paired_surfaces, list) or not 1 <= len(paired_surfaces) <= 32:
            raise ValueError("Connect ECHO Paired Surface evidence")
        backgrounds = _mask_tensor_to_u8(source_background_mask, name="source_background_mask")
        ref_backgrounds = _mask_tensor_to_u8(reference_background_mask, name="reference_background_mask")
        protection = _mask_tensor_to_u8(protect_mask, name="protect_mask")
        if backgrounds is None or ref_backgrounds is None:
            raise ValueError("Outdoor background masks are required, with white=background")
        outputs, reports = [], []
        for i, src in enumerate(sources):
            sim = Image.fromarray(src, mode="RGB")
            rim = Image.fromarray(references[0 if len(references) == 1 else i], mode="RGB")
            sm = _mask_image(backgrounds, i, batch_size, sim.size, name="source_background_mask")
            rm = _mask_image(ref_backgrounds, i, batch_size, rim.size, name="reference_background_mask")
            protected = _mask_image(protection, i, batch_size, sim.size, name="protect_mask")
            grouped = {"background": [], "person": []}
            for item in paired_surfaces:
                if not isinstance(item, dict) or set(item) != {"region", "name", "source", "reference"} or item["region"] not in grouped:
                    raise ValueError("Invalid ECHO paired-surface schema")
                # Do not silently coerce user-created objects to valid image masks.
                for key in ("source", "reference"):
                    if not isinstance(item[key], np.ndarray) or item[key].dtype != np.uint8 or item[key].ndim != 3:
                        raise ValueError("Paired surface masks must come from ECHO Paired Surface")
                grouped[item["region"]].append(OutdoorAnchor(
                    item["name"],
                    _mask_image(item["source"], i, batch_size, sim.size, name="source_sample"),
                    _mask_image(item["reference"], i, batch_size, rim.size, name="reference_sample"),
                    evidence="user_paired_surface"))
            regions = []
            for name, anchors in grouped.items():
                if not anchors:
                    continue
                sd, rd = (sm, rm) if name == "background" else (
                    Image.fromarray(255-np.asarray(sm)), Image.fromarray(255-np.asarray(rm)))
                regions.append(OutdoorRegion(name, sd, rd, tuple(anchors)))
            output, report = match_outdoor(sim, rim, regions=tuple(regions), protected_mask=protected, strength=strength)
            outputs.append(np.asarray(output))
            report.update(batch_index=i, tensor_policy="ComfyUI float IMAGE assumed sRGB, canonicalized to 8-bit")
            reports.append(report)
        import torch
        return torch.from_numpy(np.stack(outputs).astype(np.float32)/255.), json.dumps(reports, ensure_ascii=False, allow_nan=False)

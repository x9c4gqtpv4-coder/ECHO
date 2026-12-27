"""Optional macOS acceleration for the existing bounded OKLab transforms."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .color import srgb_to_linear
from .sku_pipeline import apply_region_plans
from .transfer import _bounded_luminance_curve


def _library_path():
    override = os.getenv("ECHO_RENDER_LIBRARY")
    if override:
        return Path(override).expanduser().resolve()
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "native/libecho_render.dylib"
    return Path(__file__).resolve().parents[2] / "tools/fast_render/bin/libecho_render.dylib"


@lru_cache(maxsize=2)
def _kernel(path):
    try:
        fn = ctypes.CDLL(str(path)).echo_render_v1
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_size_t, ctypes.c_int] + [ctypes.c_void_p] * 9
    fn.restype = None
    return fn


def native_available():
    return _kernel(_library_path()) is not None


@lru_cache(maxsize=2)
def _edge_kernel(path):
    try:
        fn = ctypes.CDLL(str(path)).echo_edge_v2
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*7
    fn.restype = None
    return fn


def edge_kernel():
    return _edge_kernel(_library_path())


@lru_cache(maxsize=2)
def _mix_kernel(path):
    try:
        fn = ctypes.CDLL(str(path)).echo_mix_v1
    except (AttributeError, OSError):
        return None
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_float]*2 + [ctypes.c_void_p]*5
    fn.restype = None
    return fn


def mix_kernel():
    return _mix_kernel(_library_path())


_LINEAR = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)


def _render(kernel, rgb, regions, protect=None):
    """Validate the memory layout before handing borrowed array pointers to C."""
    fp = rgb.dtype == np.float32
    dtype = np.float32 if fp else np.uint8
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != dtype or not 1 <= len(regions) <= 2:
        raise ValueError("Expected one or two regions and matching HxWx3 RGB data")
    rgb = np.require(rgb, requirements=["C", "A"])
    shape = rgb.shape[:2]
    masks = [None, None]
    params = np.zeros((2, 4), np.float32)
    curves = np.zeros((2, 4097), np.float64)
    for j, (mask, y, strength, cap, da, db) in enumerate(regions):
        if mask.shape != shape or mask.dtype != dtype or y.shape != (4097,):
            raise ValueError("Invalid native mask or curve layout")
        masks[j] = np.require(mask, requirements=["C", "A"])
        curves[j] = y
        params[j] = strength, cap, da, db
    if not np.isfinite(params).all() or not np.isfinite(curves).all():
        raise ValueError("Non-finite native render parameters")
    if protect is not None:
        if protect.shape != shape or protect.dtype != np.float32:
            raise ValueError("Invalid protection mask layout")
        protect = np.require(protect, requirements=["C", "A"])
    output = np.empty_like(rgb)
    counts = np.zeros(3, np.uint64)
    arrays = (rgb, output, *masks, protect, curves, params, _LINEAR, counts)
    kernel(rgb.size // 3, fp, *(a.ctypes.data if a is not None else None for a in arrays))
    if counts[2]:
        raise RuntimeError("Native renderer changed non-editable pixels")
    return output, int(counts[1]), int(counts[0]), int(counts[2])


def try_render_float(rgb, curves, protection, tile_rows=128):
    """Internal hook after renderer_v2 has validated pixels, plans and protection."""
    kernel = _kernel(_library_path())
    if kernel is None:
        return None
    # Work is split by pixel count natively, independent of NumPy tile height.
    regions = [(m, y, p.strength, p.luminance_cap, da, db)
               for p, m, _x, y, da, db, identity in curves if not identity and p.strength]
    if not regions:
        return rgb.copy(), 0, 0
    if rgb.dtype != np.float32:
        raise ValueError("Expected prevalidated float32 RGB")
    return _render(kernel, rgb, regions, protection)[:3]


def apply_region_plans_fast(image, plans, *, tile_rows=256, edge_mix=None):
    """Accelerate 8-bit RGB background-only or background + person rendering."""
    kernel = _kernel(_library_path())
    if kernel is None or image.mode != "RGB" or not 1 <= len(plans) <= 2:
        output, report = apply_region_plans(image, plans, tile_rows=tile_rows)
        if edge_mix is not None and report["plans"]:
            source, encoded = np.asarray(image), np.array(output)
            report["edge_mix"] = edge_mix.apply(source, encoded, plans, apply_region_plans_fast)
            noop = np.array_equal(encoded, source)
            report.update(no_op=noop, no_op_reason="encoded_pixels_unchanged" if noop else None)
            output = Image.fromarray(encoded)
        return output, report
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError("tile_rows must be a positive integer")
    if all(p.source.l_quantiles == p.target.l_quantiles
           and p.source.a_median == p.target.a_median
           and p.source.b_median == p.target.b_median for p in plans):
        return apply_region_plans(image, plans, tile_rows=tile_rows)
    regions, details = [], []
    for p in plans:
        if p.mask.mode != "L" or p.mask.size != image.size:
            raise ValueError("Region mask must be an exact-size 8-bit grayscale image")
        if not np.isfinite(p.strength) or not 0 <= p.strength <= 1:
            raise ValueError("Region strength must be finite in [0,1]")
        if any(not np.isfinite(v) or v < 0 for v in (p.luminance_cap, p.chroma_cap)):
            raise ValueError("Region adjustment caps must be finite and non-negative")
        for stats in (p.source, p.target):
            if (len(stats.l_quantiles) != 7 or
                    not np.isfinite((*stats.l_quantiles, stats.a_median, stats.b_median)).all()):
                raise ValueError("Expected seven finite luminance samples and finite chroma")
        _, y = _bounded_luminance_curve(p.source.l_quantiles, p.target.l_quantiles)
        raw = [p.target.a_median - p.source.a_median, p.target.b_median - p.source.b_median]
        da, db = np.clip(raw, -p.chroma_cap, p.chroma_cap)
        regions.append((np.asarray(p.mask), y, p.strength, p.luminance_cap, da, db))
        details.append({
            "region": p.name, "strength": p.strength, "luminance_cap": p.luminance_cap,
            "chroma_cap": p.chroma_cap,
            "requested_luminance_delta_median": round(p.target.l_quantiles[3] - p.source.l_quantiles[3], 7),
            "requested_chroma_delta": [round(v, 7) for v in raw],
            "chroma_cap_hit": any(abs(v) > p.chroma_cap for v in raw),
        })
    source = np.asarray(image)
    encoded, clipped, edited, unauthorized = _render(kernel, source, regions)
    extra = {}
    if edge_mix is not None:
        extra["edge_mix"] = edge_mix.apply(source, encoded, plans, apply_region_plans_fast,
                                           masks=[r[0] for r in regions])
    noop = np.array_equal(encoded, source)
    return Image.fromarray(encoded), {
        "no_op": noop, "no_op_reason": "encoded_pixels_unchanged" if noop else None,
        "editable_pixels": edited, "newly_clipped_pixels": clipped,
        "newly_clipped_percent_of_editable": round(100.0 * clipped / max(edited, 1), 6),
        "unauthorized_changed_pixels": unauthorized,
        "mask_alignment_status": "unverified_not_implied_by_unchanged_outside_pixels",
        "plans": details, **extra,
    }

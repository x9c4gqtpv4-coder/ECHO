"""Vision proposals with one evidence-gated check for missed regions."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .masking import vision_person_mask


# Serialize the Vision model, not decoding, edge refinement, or export. Some
# macOS releases crash while initializing semantic detectors concurrently.
_VISION_LOCK = Lock()


@lru_cache(maxsize=2)
def _kernel(path, object_mask):
    try:
        library = ctypes.CDLL(str(path))
        fn = library.echo_object_v1 if object_mask else library.echo_vision_v1
    except (AttributeError, OSError):
        return None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    fn.restype = ctypes.c_int32
    return fn


def vision_kernel(*, object_mask=False):
    path = os.environ.get('ECHO_VISION_LIBRARY')
    if not path:
        if hasattr(sys, '_MEIPASS'):
            path = Path(sys._MEIPASS) / 'native/libecho_vision.dylib'
        else:
            path = Path(__file__).resolve().parents[2] / 'tools/fast_render/bin/libecho_vision.dylib'
    return _kernel(Path(path).expanduser().resolve(), object_mask)


def person_proposal(image, path, *, fallback=vision_person_mask, diagnostics=None):
    return _proposal(image, path, fallback, object_mask=False, diagnostics=diagnostics)


def maybe_object_proposal(image, prior):
    """A single uncropped item on plain backing, or None. Never a skin/person target."""
    if prior.mode != 'L' or prior.size != image.size:
        raise ValueError('Expected matching grayscale person mask')
    if prior.getextrema()[1] >= 128:
        return None
    return _proposal(image, None, None, object_mask=True)


def _isolated_item(image, mask):
    # A single Vision instance can group disconnected panels or miss a sleeve.
    # Check both shape and leftover background at low cost before enlarging it.
    step = max(1, (max(image.size) + 191) // 192)
    a = np.asarray(mask.reduce(step))
    inside, outside = a >= 230, a <= 16
    if (not .05 <= inside.mean() <= .8 or outside.mean() < .15
            or np.mean(~(inside | outside)) > .08):
        return False
    footprint = Image.fromarray((a > 64).astype(np.uint8)).copy()
    x0, y0, x1, y1 = footprint.getbbox()
    if min(x0, y0, footprint.width - x1, footprint.height - y1) < 2:
        return False
    y, x = np.unravel_index(np.argmax(a), a.shape)
    ImageDraw.floodfill(footprint, (int(x), int(y)), 0)
    if footprint.getbbox():
        return False
    rgb = np.asarray(image.reduce(step))
    distance = np.max(np.abs(rgb - np.median(rgb[outside], axis=0)), axis=2)
    contrast = np.median(distance[inside])
    return contrast >= 32 and np.quantile(distance[outside], .995) <= min(30, .4 * contrast)


def _vision_mask(small, *, object_mask):
    fn = vision_kernel(object_mask=object_mask)
    if fn:
        rgb = np.ascontiguousarray(small, dtype=np.uint8)
        coverage = np.zeros(rgb.shape[:2], np.uint8)
        with _VISION_LOCK:
            status = fn(rgb.ctypes.data, small.width, small.height, coverage.ctypes.data)
        if status == 0:
            # Vision can leave a one-sample faint rim at the frame. Suppress
            # only that rim before enlargement, never threshold hair or
            # clothes near a supported contour or touch an external mask.
            if min(coverage.shape) >= 25:
                for side in (coverage, coverage[::-1], coverage.T, coverage.T[::-1]):
                    nearby = side[:13].max(axis=0) > 8
                    supported = np.convolve(nearby, np.ones(25, bool), 'same')
                    side[0, ~supported] = 0
            return Image.fromarray(coverage)
    return None


def _backdrop_delta(rgb, outside, y, x):
    """Distance from a ramp fitted between visible exterior samples."""
    left = outside.argmax(1)
    right = outside.shape[1]-1-outside[:, ::-1].argmax(1)
    t = (x-left[y])/np.maximum(1, right[y]-left[y])
    base = rgb[y, left[y]].astype(np.int16)
    backdrop = base + t[:, None]*(rgb[y, right[y]]-base)
    delta = np.abs(rgb[y, x]-backdrop).max(1)
    return np.where(outside[y, left[y]] & (t > 0) & (t < 1), delta, np.inf)


def _scan_rows(rgb, inside, outside, seams, gaps):
    """Find material crossing a false edge, or exterior between two opaque sides."""
    width = inside.shape[1]
    if width < 21:
        return
    # Look from both directions. A nearby prop separated by empty space fails
    # the midpoint check. Compare to the backdrop along this scan, not the
    # variation of the entire image. Explicit slicing avoids wraparound.
    for direction in (1, -1):
        im, fg, bg = (arr[:, ::direction] for arr in (rgb, inside, outside))
        y, x = np.nonzero(fg[:, :-6] & bg[:, 6:])
        far = np.minimum(x+18, width-1)
        edge = im[y, x+6]
        contrast = np.abs(edge-im[y, far]).max(1)
        drift = np.maximum(np.abs(edge-im[y, x]), np.abs(edge-im[y, x+3])).max(1)
        seams[:, ::direction][y, x+6] |= bg[y, far] & (contrast >= 8) & (drift < np.minimum(18, .36*contrast))

    # A foreground stripe can pass this test too. A second model must confirm
    # the opening before any pixel is removed.
    y, x = np.nonzero(inside)
    distance = _backdrop_delta(rgb, outside, y, x)
    for radius in (8, 16):
        check = (distance < 10) & (x >= radius) & (x < width-radius)
        i, j = y[check], x[check]
        a, b = rgb[i, j-radius]-rgb[i, j], rgb[i, j+radius]-rgb[i, j]
        contrast = np.maximum(np.minimum(a, b), np.minimum(-a, -b)).max(1)
        gaps[i, j] |= (inside[i, j-radius] & inside[i, j+radius]
                       & (contrast >= 8) & (distance[check] < .25*contrast))


def _connected(eligible, seeds):
    """Keep only connected components corroborated by both types of evidence."""
    joined = Image.fromarray(eligible.astype(np.uint8)).copy()
    for y, x in zip(*np.nonzero(seeds & eligible)):
        point = int(x), int(y)
        if joined.getpixel(point) == 1:
            ImageDraw.floodfill(joined, point, 2)
    return np.asarray(joined) == 2


def _region(grid, size, step):
    band = Image.fromarray(grid.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(5))
    return band.resize(size, Image.Resampling.BILINEAR,
                       box=(0, 0, size[0]/step, size[1]/step))


def _plausible_opening(image, prior, candidate):
    # A confirmed seed can still lead into a connected tab of fabric. Veto
    # the whole removal if it also eats colours absent from the backdrop.
    rgb, a = np.asarray(image), np.asarray(prior)
    step = max(1, max(image.size)//192)
    exterior = rgb[::step, ::step][a[::step, ::step] <= 16]
    removed = rgb[(a >= 230) & (np.asarray(candidate) <= 32)]
    if min(len(exterior), len(removed)) < 8:
        return False
    lo, hi = np.quantile(exterior, (.01, .99), axis=0)
    return np.all((removed >= lo-4) & (removed <= hi+4), axis=1).mean() >= .97


def _fine_gap_seeds(image, mask):
    """Retain a sustained narrow opening lost by the coarse 3×3 screen.

    These are suspicion seeds, never edit permissions. A separate instance
    prediction must agree before any foreground is removed. At most 512px
    is scanned, and isolated lines/short texture fragments are discarded.
    """
    if max(image.size) <= 384:
        return None
    step = max(1, (max(image.size)+511)//512)
    a = np.asarray(mask.reduce(step))
    inside, outside = a >= 230, a <= 16
    rgb = np.asarray(image.reduce(step), np.int16)
    seams, gaps = np.zeros_like(inside), np.zeros_like(inside)
    for axis in (0, 1):
        _scan_rows(*(arr.swapaxes(axis, 1) for arr in (rgb, inside, outside, seams, gaps)))
    if np.count_nonzero(gaps) < 12:
        return None
    # Join sparse observations along a curved gap before assessing their
    # support. Do not dilate those seeds into authority to alter pixels.
    joined = Image.fromarray(gaps.astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    seeds = np.zeros_like(gaps)
    while joined.getbbox():
        y, x = np.argwhere(np.asarray(joined))[0]
        before = np.asarray(joined).copy()
        ImageDraw.floodfill(joined, (int(x), int(y)), 0)
        component = (before != np.asarray(joined)) & gaps
        ys, xs = np.nonzero(component)
        width, height = np.ptp(xs)+1, np.ptp(ys)+1
        short, long = min(width, height), max(width, height)
        if len(xs) >= 12 and 2 <= short <= .4*long and long >= 12:
            seeds |= component
    return (seeds, step) if np.any(seeds) else None


def _narrow_opening(image, mask, obj, region, step):
    """Refit one supported slit without keying the entire person by colour."""
    box = region.getbbox()
    if not box:
        return mask
    rgb = np.asarray(image.crop(box), np.float32)
    alpha = np.asarray(mask.crop(box))
    other = np.asarray(obj.crop(box))
    support = np.asarray(region.crop(box)) >= 128
    # Marginal channel ranges alone admit unseen combinations (e.g. tan
    # ribbing on a grey ramp). Learn a joint colour only from confident,
    # connected instance evidence and check it against the exterior.
    stride = max(1, max(image.size)//192)
    outer = np.asarray(mask)[::stride, ::stride] <= 16
    samples = np.asarray(image)[::stride, ::stride][outer]
    if len(samples) < 8:
        return mask
    lo, hi = np.quantile(samples, (.01, .99), axis=0).astype(np.float32)
    outside = np.maximum(lo-rgb, rgb-hi).max(axis=2)
    anchors = support & (alpha >= 230) & (other <= 32) & (outside <= 3)
    if anchors.sum() < 12:
        return mask
    offset = rgb - np.median(rgb[anchors], axis=0)
    distance = np.maximum(np.abs(offset).max(2), np.ptp(offset, axis=2))
    if np.mean(distance[anchors] <= 7) < .75:
        return mask
    # Permit at most one inference cell of error. Only grow through a
    # contiguous backing colour, never across even a narrow solid rib.
    inner = (other <= 128) & support & (distance <= 7)
    near = Image.fromarray(inner.astype(np.uint8)).filter(ImageFilter.MaxFilter(2*step+1))
    eligible = (np.asarray(near) > 0) & support & (alpha >= 230)
    similarity = np.clip((11-distance)/5, 0, 1) * np.clip((6-outside)/4, 0, 1)
    keep = _connected(eligible & (similarity > 0), anchors & (similarity >= .8))
    patch = np.rint(alpha * (1 - similarity * keep)).astype(np.uint8)
    result = mask.copy()
    result.paste(Image.fromarray(patch), box)
    return result


def refine_opening(image, proposal, bounds):
    """Resolve an enclosed slit at source resolution, within a solid fabric patch."""
    x, y, right, bottom = bounds
    if (right-x)*(bottom-y) > 1_000_000:
        return None
    a = np.asarray(proposal.crop(bounds))
    core = a < 32
    if core.sum() < 32 or core.mean() > .55:
        return None
    rgb = np.asarray(image.crop(bounds), np.float32)
    center = np.median(rgb[core], axis=0)
    delta = rgb - center
    distance = np.maximum(np.abs(delta).max(2), np.ptp(delta, axis=2))
    # Remove one-pixel bridges before checking connectivity. Do not allow
    # an opening to escape the patch or to swallow a neighbouring stripe.
    opacity = Image.fromarray(np.rint(255*np.clip((distance-9)/3, 0, 1)).astype(np.uint8))
    eroded = np.asarray(opacity.filter(ImageFilter.MaxFilter(3)))
    keep = _connected(eroded < 255, core & (eroded < 32))
    if (keep[[0, -1]].any() or keep[:, [0, -1]].any()
            or keep.sum() > 1.4*(a < 128).sum() or keep[core].mean() < .75):
        return None
    patch = Image.fromarray(np.where(keep, eroded, 255).astype(np.uint8))
    blur = min(1.5, max(.5, max(image.size)/3200))
    return patch.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(blur))


def _recover_extension(image, mask, *, diagnostics=None):
    """Use one independent object proposal, restricted to suspicious regions."""
    step = max(1, (max(image.size)+191)//192)
    a = np.asarray(mask.reduce(step))
    inside, outside = a >= 230, a <= 16
    if inside.mean() < .05 or outside.mean() < .15:
        return None
    rgb = np.asarray(image.reduce(step), np.int16)
    seams, gaps = np.zeros_like(outside), np.zeros_like(outside)
    for axis in (0, 1):
        _scan_rows(*(arr.swapaxes(axis, 1) for arr in (rgb, inside, outside, seams, gaps)))
    # Reject isolated texture and individual ribs, including bright lines on
    # dark fabric. Require both area and contiguous evidence.
    gaps = np.asarray(Image.fromarray(gaps.astype(np.uint8)).filter(ImageFilter.MinFilter(3))) > 0
    missing = seams.sum() >= max(8, .0015*a.size)
    filled = gaps.sum() >= max(8, .001*a.size)
    fine = None if filled else _fine_gap_seeds(image, mask)
    if not (missing or filled or fine is not None):
        return None
    report = {} if diagnostics is None else diagnostics
    report['secondary_inference'] = True
    obj = _vision_mask(image, object_mask=True)
    result = mask
    if obj is not None:
        coverage = np.asarray(obj.reduce(step))
        secondary = coverage >= 200
        agreed = (secondary[inside].mean() >= (.80 if filled else .92)
                  and (secondary & outside).sum() <= .30*inside.sum())
        if agreed and missing:
            added = _connected(secondary & outside, seams)
            if added.mean() >= .004:
                region = _region(added, image.size, step)
                # Reject even a connected object-mask overreach where pixels
                # match the visible backdrop. Never shrink the person here.
                addition = np.array(ImageChops.multiply(obj, region))
                exterior = np.asarray(mask) <= 16
                y, x = np.nonzero(exterior & (addition > 0))
                spill = _backdrop_delta(np.asarray(image), exterior & (addition == 0), y, x) < 2
                addition[y[spill], x[spill]] = 0
                result = ImageChops.lighter(result, Image.fromarray(addition))
                report.setdefault('localized_repairs', []).append('clothing_extension')
                missing = added[seams].mean() < .80 or not spill.size or spill.mean() > .10
        if agreed and filled:
            removed = _connected(inside & (coverage <= 32), gaps)
            if removed[gaps].mean() >= .8:
                region = _region(removed, image.size, step)
                candidate = ImageChops.lighter(obj, ImageChops.invert(region))
                if _plausible_opening(image, mask, candidate):
                    result = ImageChops.darker(result, candidate)
                    report.setdefault('localized_repairs', []).append('interior_gap')
                    filled = False
        if agreed and fine is not None:
            seeds, fine_step = fine
            primary = np.asarray(mask.reduce(fine_step)) >= 230
            # A narrow opening can have mixed cells when reduced. Keep
            # those corroborating cells, then refine within one grid cell.
            independent = np.asarray(obj.reduce(fine_step)) <= 80
            removed = _connected(primary & independent, seeds)
            report['fine_gap_seed_count'] = int(seeds.sum())
            report['fine_gap_grid'] = list(seeds.shape[::-1])
            # A second detector alone is insufficient. Every removed opaque
            # colour must still look like the visible exterior. This veto
            # catches an opening connected to a falsely eroded fabric tab.
            if removed[seeds].mean() >= .8:
                region = _region(removed, image.size, fine_step)
                candidate = _narrow_opening(image, mask, obj, region, fine_step)
                if candidate is not mask and _plausible_opening(image, mask, candidate):
                    x, y, right, bottom = region.getbbox()
                    pad = 3*fine_step
                    bounds = [x-pad, y-pad, right+pad, bottom+pad]
                    if (min(bounds) > 0 and bounds[2] < image.width and bounds[3] < image.height
                            and mask.crop(bounds).getextrema()[0] == 255 and not missing):
                        report['opaque_gap_bounds'] = bounds
                    result = ImageChops.darker(result, candidate)
                    report.setdefault('localized_repairs', []).append('interior_gap_fine')
                    fine = None
    if missing:
        report.setdefault('review_reasons', []).append('suspected_missing_clothing')
    if filled or fine is not None:
        report.setdefault('review_reasons', []).append('suspected_filled_gap')
    return None if result is mask else result


def _proposal(image, path, fallback, *, object_mask, diagnostics=None):
    if image.mode != 'RGB' or min(image.size) < 3 or image.width * image.height > 32_000_000:
        raise ValueError('Vision requires oriented sRGB, 3×3 through 32 MP')
    # Vision predicts at model resolution. Use the exact source for the subsequent edge solve.
    step = max(1, (max(image.size) + 1599) // 1600)
    small = image.reduce(step) if step > 1 else image
    mask = _vision_mask(small, object_mask=object_mask)
    backend = 'vision_object' if object_mask else 'vision_memory'
    if object_mask:
        if mask is None or not _isolated_item(small, mask):
            return None
    elif mask is None:
        mask = fallback(path, canonical_image=small)
        backend = 'vision_helper'
    else:
        extension = _recover_extension(small, mask, diagnostics=diagnostics)
        if extension is not None:
            mask, backend = extension, 'vision_memory+object_extension'
    if mask.mode != 'L' or mask.size != small.size:
        raise RuntimeError('Vision returned unexpected geometry')
    if step > 1:
        mask = mask.resize(image.size, Image.Resampling.BILINEAR,
                           box=(0, 0, image.width / step, image.height / step))
        if diagnostics and 'opaque_gap_bounds' in diagnostics:
            diagnostics['opaque_gap_bounds'] = [
                min(n * step, image.size[i % 2]) for i, n in enumerate(diagnostics['opaque_gap_bounds'])
            ]
    return mask, backend

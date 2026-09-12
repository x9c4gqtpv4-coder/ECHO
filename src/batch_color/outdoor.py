"""Opt-in paired-surface outdoor matching; never changes the frozen A0 path.

The masks define two edit domains, not illumination truth. Paired material
samples remove area/composition weighting; they do not prove semantic identity.
All estimation is display-referred sRGB. No camera EV, relighting, segmentation,
physical whitepoint recovery, generative detail or quality approval is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from PIL import Image

from batch_color.color import linear_to_srgb, srgb_to_linear


_Y = np.array([.2126, .7152, .0722], dtype=np.float64)
_GRID = np.linspace(0., 1., 8193)


def validate_workload(source_size, reference_size, region_count, anchor_count, tile_rows=256):
    """Conservative admission estimate, NOT a measured RSS/OS memory guarantee."""
    for size in (source_size, reference_size):
        if len(size) != 2 or any(type(v) is not int or v < 8 for v in size):
            raise ValueError("Outdoor image dimensions must be integers >=8")
        if size[0]*size[1] > 32_000_000:
            raise ValueError("Outdoor image exceeds 32 megapixel admission limit")
    if type(region_count) is not int or not 1 <= region_count <= 2:
        raise ValueError("Outdoor workload requires 1..2 regions")
    if type(anchor_count) is not int or not region_count <= anchor_count <= 16*region_count:
        raise ValueError("Outdoor workload requires 1..16 anchors per region")
    if type(tile_rows) is not int or not 1 <= tile_rows <= 4096:
        raise ValueError("tile_rows must be an integer in [1,4096]")
    pixels = source_size[0]*source_size[1]+reference_size[0]*reference_size[1]
    estimated = pixels*(24+4*region_count+anchor_count)
    estimated += min(source_size[1], tile_rows)*source_size[0]*240 + 32*1024**2
    if estimated > 1536*1024**2:
        raise ValueError("Outdoor estimated working memory exceeds 1536 MiB; reduce image size or anchor count explicitly")
    return {"estimated_working_bytes": estimated, "budget_bytes": 1536*1024**2,
            "scope": "conservative core admission estimate; excludes host/ComfyUI tensor storage; not OS guarantee"}


@dataclass(frozen=True)
class OutdoorAnchor:
    name: str
    source_mask: Image.Image
    reference_mask: Image.Image
    evidence: str = "unconfirmed"


@dataclass(frozen=True)
class OutdoorRegion:
    name: str
    source_mask: Image.Image
    reference_mask: Image.Image
    anchors: tuple[OutdoorAnchor, ...]


def _rgb(image, name):
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError(f"{name} must be a canonical 8-bit sRGB RGB image")
    if min(image.size) < 8:
        raise ValueError(f"{name} must be at least 8 x 8")
    return np.asarray(image, dtype=np.uint8)


def _mask(mask, size, name):
    if not isinstance(mask, Image.Image) or mask.mode != "L" or mask.size != size:
        raise ValueError(f"{name} must be exact-size 8-bit L; no implicit resizing")
    return np.asarray(mask, dtype=np.float32) / 255.


def _digest(image):
    h = hashlib.sha256()
    h.update(str((image.size, image.mode)).encode())
    h.update(image.tobytes())
    return h.hexdigest()


def _sample(rgb, sample, domain, name):
    # Membership is used only to select statistics. Never turn this threshold
    # into rendering opacity, and never sample antialiased foreground edges.
    if np.any((sample > 0) & (domain < .95)):
        raise ValueError(f"{name}: sample extends outside its region core")
    selected = sample >= .95
    total = int(np.count_nonzero(selected))
    if total < 64:
        raise ValueError(f"{name}: at least 64 core sample pixels required")
    # Stream selected index ranks: no full selected-RGB or full nonzero-index copy.
    ranks = np.linspace(0, total-1, min(total, 20000)).astype(np.int64)
    indices, count = [], 0
    flattened = selected.ravel()
    for start in range(0, flattened.size, 131072):
        local = np.flatnonzero(flattened[start:start+131072])
        lo, hi = np.searchsorted(ranks, [count, count+len(local)])
        if hi > lo:
            indices.append(local[ranks[lo:hi]-count]+start)
        count += len(local)
    pixels = rgb.reshape(-1, 3)[np.concatenate(indices)]
    linear = srgb_to_linear(pixels.astype(np.float32)/255.).astype(np.float64)
    luminance = linear @ _Y
    valid = (np.min(pixels, axis=1) > 2) & (np.max(pixels, axis=1) < 253)
    valid &= luminance > .003
    clipped_fraction = 1. - float(np.mean(valid))
    if np.count_nonzero(valid) < 64 or clipped_fraction > .5:
        raise ValueError(f"{name}: insufficient unclipped evidence; choose another sample")
    linear, luminance = linear[valid], luminance[valid]
    order = np.argsort(luminance, kind="stable")
    slices = np.array_split(order, 3)
    chroma = np.log2(linear[:, [0, 2]] / linear[:, 1, None])
    return {
        "luminance": np.array([np.median(luminance[s]) for s in slices]),
        "log_chroma": np.array([np.median(chroma[s], axis=0) for s in slices]),
        "pixels": int(len(pixels)), "usable_pixels": int(len(linear)),
        "discarded_fraction": clipped_fraction,
    }


def _merge_points(points):
    """Collapse nearby brightness anchors with equal per-material weights.

    Inconsistent target light or color at the SAME source brightness cannot be
    explained by a single region curve. Refuse that model rather than painting
    a spatial correction from unrelated reference coordinates.
    """
    ordered = sorted(points, key=lambda p: p[0])
    groups = []
    for point in ordered:
        if not groups or abs(np.log2(point[0]/groups[-1][0][0])) > .12:
            groups.append([point])
        else:
            groups[-1].append(point)
    merged, reasons = [], []
    for group in groups:
        # A material with three points in a bin must not outvote another material.
        by_anchor = {}
        for point in group:
            by_anchor.setdefault(point[4], []).append(point[:4])
        # Check BEFORE collapsing: one wall sample can itself hide two illuminants.
        for candidates in by_anchor.values():
            v = np.asarray(candidates)
            if np.ptp(np.log2(v[:, 1]/v[:, 0])) > .45 or np.max(np.ptp(v[:, 2:4], axis=0)) > .45:
                reasons.append("CONFLICTING_SURFACES_OR_MIXED_LIGHT_AT_SAME_BRIGHTNESS")
        representatives = np.array([np.median(v, axis=0) for v in by_anchor.values()])
        evs = np.log2(representatives[:, 1]/representatives[:, 0])
        if np.ptp(evs) > .45 or np.max(np.ptp(representatives[:, 2:4], axis=0)) > .45:
            reasons.append("CONFLICTING_SURFACES_OR_MIXED_LIGHT_AT_SAME_BRIGHTNESS")
        merged.append(np.median(representatives, axis=0))
    values = np.array(merged)
    if len(values) > 1 and np.any(np.diff(values[:, 1]) <= 0):
        reasons.append("NON_MONOTONE_TARGET_TONE")
    return values, sorted(set(reasons))


def _fit(source, reference, region, source_domain, ref_domain, protection):
    points, evidence = [], []
    for anchor_id, anchor in enumerate(region.anchors):
        if not isinstance(anchor, OutdoorAnchor) or not isinstance(anchor.name, str) or not anchor.name.strip():
            raise ValueError("Every anchor requires a nonempty name")
        if anchor.evidence != "user_paired_surface":
            raise ValueError("Outdoor samples require evidence='user_paired_surface'")
        sm = _mask(anchor.source_mask, region.source_mask.size, anchor.name+" source sample")
        rm = _mask(anchor.reference_mask, region.reference_mask.size, anchor.name+" reference sample")
        # Protected pixels have no authority over the fitted transform.
        sm = sm * (protection == 0)
        s = _sample(source, sm, source_domain, anchor.name+" source")
        r = _sample(reference, rm, ref_domain, anchor.name+" reference")
        ev = np.log2(r["luminance"]/s["luminance"])
        color = r["log_chroma"]-s["log_chroma"]
        for i in range(3):
            points.append((s["luminance"][i], r["luminance"][i], color[i, 0], color[i, 1], anchor_id))
        evidence.append({
            "name": anchor.name, "evidence": anchor.evidence,
            "semantic_identity_verified": False,
            "source_sample_sha256": _digest(anchor.source_mask),
            "reference_sample_sha256": _digest(anchor.reference_mask),
            "source_linear_y": s["luminance"].tolist(),
            "reference_linear_y": r["luminance"].tolist(),
            "relative_display_stops": ev.tolist(),
            "log_rg_bg_shift": color.tolist(),
            "source_discarded_fraction": s["discarded_fraction"],
            "reference_discarded_fraction": r["discarded_fraction"],
            "source_usable_pixels": s["usable_pixels"],
            "reference_usable_pixels": r["usable_pixels"],
        })
    values, reasons = _merge_points(points)
    stops = np.log2(values[:, 1]/values[:, 0])
    if np.max(np.abs(stops)) > 2.:
        reasons.append("EXPOSURE_EXCEEDS_TWO_STOP_MODEL_LIMIT")
    if np.max(np.abs(values[:, 2:4])) > 1.:
        reasons.append("COLOR_GAIN_EXCEEDS_ONE_STOP_MODEL_LIMIT")
    x = np.r_[0., values[:, 0], 1.]
    y = np.r_[0., values[:, 1], 1.]
    slopes = np.diff(y)/np.maximum(np.diff(x), 1.e-12)
    if np.min(slopes) < .08 or np.max(slopes) > 12.:
        reasons.append("TONE_SLOPE_OUTSIDE_DETAIL_SAFETY_LIMIT")
    # Smooth the 1-D curve, NOT the image. Positive slopes preserve tone ordering.
    tone = np.interp(_GRID, x, y)
    for _ in range(4):
        tone[1:-1] = .25*tone[:-2] + .5*tone[1:-1] + .25*tone[2:]
    if np.max(np.abs(values[:, 2:4])) < 1.e-7 and np.max(np.abs(x-y)) < 1.e-7:
        tone = _GRID.copy()
        values[:, 2:4] = 0.
    color_axes = np.log2(np.maximum(values[:, 0], 1.e-8))
    report = {
        "name": region.name, "quality_status": "limited" if reasons else "review",
        "applied": not reasons, "reasons": sorted(set(reasons)), "anchors": evidence,
        "source_mask_sha256": _digest(region.source_mask),
        "reference_mask_sha256": _digest(region.reference_mask),
        "relative_display_stops_median": float(np.median(stops)),
        "relative_display_stops_range": [float(min(stops)), float(max(stops))],
        "mixed_tone_or_light_evidence": bool(reasons or np.ptp(stops) > .45 or np.max(np.ptp(values[:, 2:4], axis=0)) > .35),
        "source_luminance_anchors": values[:, 0].tolist(),
        "target_luminance_anchors": values[:, 1].tolist(),
        "log_rg_bg_shift": values[:, 2:4].tolist(),
        "tone_slope_min": float(np.min(np.diff(tone))*8192),
        "tone_slope_max": float(np.max(np.diff(tone))*8192),
        "area_weighting": "equal_per_anchor_not_pixels",
        "spatial_reference_matching": False,
        "luminance_support_range": [float(values[0, 0]), float(values[-1, 0])],
        "extrapolation_policy": "black/white anchored, bounded by 2 stops; color holds nearest measured ratio",
    }
    return (tone, color_axes, values[:, 2:4]), report


def _map_region(linear, model):
    tone, axes, shifts = model
    original_y = linear @ _Y
    target_y = np.interp(original_y, _GRID, tone)
    log_y = np.log2(np.maximum(original_y, 1.e-8))
    rg = np.interp(log_y, axes, shifts[:, 0])
    bg = np.interp(log_y, axes, shifts[:, 1])
    # Separate chromatic gain from brightness so WB cannot double-apply exposure.
    tinted = linear * np.stack((np.exp2(rg), np.ones_like(rg), np.exp2(bg)), axis=-1)
    tinted_y = tinted @ _Y
    candidate = tinted * (target_y/np.maximum(tinted_y, 1.e-12))[..., None]
    candidate[original_y == 0] = 0.
    # At fixed Y, shrink RGB chromaticity toward neutral until every channel fits.
    # This preserves Y and RGB hue direction, not perceptual Oklab hue. It is not
    # CSS Color 4 gamut mapping. Do not silently channel-clip photographic colors.
    delta = candidate-target_y[..., None]
    positive_limit = (1.-target_y[..., None])/np.maximum(delta, 1.e-12)
    negative_limit = target_y[..., None]/np.maximum(-delta, 1.e-12)
    limit = np.where(delta > 0, positive_limit, np.where(delta < 0, negative_limit, 1.))
    t = np.minimum(1., np.min(limit, axis=-1))
    mapped = target_y[..., None]+np.maximum(0., t)[..., None]*delta
    return np.clip(mapped, 0., 1.), np.maximum(0., 1.-t)


def match_outdoor(
    source: Image.Image, reference: Image.Image, *, regions: tuple[OutdoorRegion, ...],
    protected_mask: Image.Image | None = None, strength: float = .85, tile_rows: int = 256,
) -> tuple[Image.Image, dict]:
    """One-pass local CPU candidate with explicit paired samples and edit masks.

    Schema/evidence failures raise. A contradictory fitted region stays EXACTLY
    unchanged and is reported limited. No hidden fallback to studio/XY heuristics.
    """
    if any(not isinstance(im, Image.Image) or im.mode != "RGB" for im in (source, reference)):
        raise ValueError("Source/reference must be canonical 8-bit sRGB RGB images")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be finite in [0,1]")
    if type(tile_rows) is not int or not 1 <= tile_rows <= 4096:
        raise ValueError("tile_rows must be an integer in [1,4096]")
    if not regions or len(regions) > 2:
        raise ValueError("Supply one or two explicit outdoor regions")
    if any(not isinstance(region, OutdoorRegion) or not isinstance(region.anchors, (list, tuple)) for region in regions):
        raise ValueError("Supply OutdoorRegion instances with a list/tuple of anchors")
    workload = validate_workload(source.size, reference.size, len(regions), sum(len(x.anchors) for x in regions), tile_rows)
    s, r = _rgb(source, "source"), _rgb(reference, "reference")
    protection = np.zeros(s.shape[:2], dtype=np.float64) if protected_mask is None else _mask(protected_mask, source.size, "protected_mask")
    domains, ref_domains, names = [], [], set()
    for region in regions:
        if not isinstance(region.name, str) or region.name not in {"background", "person"} or region.name in names:
            raise ValueError("Outdoor regions must have distinct background/person names")
        names.add(region.name)
        if not region.anchors or len(region.anchors) > 16:
            raise ValueError("Each region requires 1..16 paired material anchors")
        if any(not isinstance(a, OutdoorAnchor) or not isinstance(a.name, str) for a in region.anchors):
            raise ValueError("Every anchor requires a string name and OutdoorAnchor schema")
        if len({a.name for a in region.anchors}) != len(region.anchors):
            raise ValueError("Paired anchor names must be unique")
        domains.append(_mask(region.source_mask, source.size, region.name+" source"))
        ref_domains.append(_mask(region.reference_mask, reference.size, region.name+" reference"))
    if np.max(np.sum(domains, axis=0)) > 1.+1.e-6 or np.max(np.sum(ref_domains, axis=0)) > 1.+1.e-6:
        raise ValueError("Outdoor edit regions overlap; use complementary masks")
    models, reports = [], []
    for region, sd, rd in zip(regions, domains, ref_domains):
        model, report = _fit(s, r, region, sd, rd, protection)
        models.append(model); reports.append(report)
    out = s.copy()
    compression_pixels = 0
    compression_sum = 0.
    compression_max = 0.
    editable_pixels = 0
    # If one region abstains, freeze all its support, including shared soft edges.
    blocked = np.zeros(s.shape[:2], dtype=bool)
    for domain, report in zip(domains, reports):
        if not report["applied"]:
            blocked |= domain > 0
        report["outside_sample_luminance_pixels"] = 0
        report["evaluated_edit_pixels"] = 0
    for start in range(0, source.height, tile_rows):
        end = min(source.height, start+tile_rows)
        rgb = srgb_to_linear(s[start:end].astype(np.float32)/255.).astype(np.float64)
        delta = np.zeros_like(rgb)
        weight_sum = np.zeros(rgb.shape[:2])
        compressed = np.zeros(rgb.shape[:2], dtype=bool)
        compression = np.zeros(rgb.shape[:2])
        for domain, model, report in zip(domains, models, reports):
            if not report["applied"]:
                continue
            weight = domain[start:end]*(1.-protection[start:end])*strength*(~blocked[start:end])
            mapped, limited = _map_region(rgb, model)
            delta += weight[..., None]*(mapped-rgb)
            weight_sum += weight
            compressed |= (limited > 1.e-6) & (weight > 0)
            compression = np.maximum(compression, limited*(weight > 0))
            luminance = rgb @ _Y
            low, high = report["luminance_support_range"]
            report["outside_sample_luminance_pixels"] += int(np.count_nonzero(((luminance < low) | (luminance > high)) & (weight > 0)))
            report["evaluated_edit_pixels"] += int(np.count_nonzero(weight > 0))
        editable = weight_sum > 0
        encoded = np.rint(np.clip(linear_to_srgb(rgb+delta), 0., 1.)*255).astype(np.uint8)
        encoded[~editable] = s[start:end][~editable]
        out[start:end] = encoded
        compression_pixels += int(np.count_nonzero(compressed))
        compression_sum += float(np.sum(compression))
        compression_max = max(compression_max, float(np.max(compression)))
        editable_pixels += int(np.count_nonzero(editable))
    for report in reports:
        report["outside_sample_luminance_fraction"] = report["outside_sample_luminance_pixels"]/max(1, report["evaluated_edit_pixels"])
        if report["outside_sample_luminance_fraction"] > .5:
            report["reasons"].append("MOST_EDIT_PIXELS_OUTSIDE_SAMPLED_TONE_RANGE")
    reasons = sorted({reason for report in reports for reason in report["reasons"]})
    if compression_pixels:
        reasons.append("GAMUT_COMPRESSION_REVIEW")
    if np.any(np.all(s >= 253, axis=-1)):
        reasons.append("SOURCE_HIGHLIGHT_DETAIL_MAY_ALREADY_BE_LOST")
    return Image.fromarray(out, mode="RGB"), {
        "schema": "echo-outdoor/1", "engine": "paired-surface-linear-v1",
        "status": "review", "accepted": False,
        "quality_status": "limited" if any(x["quality_status"] == "limited" for x in reports) else "review",
        "source_pixels_sha256": _digest(source), "reference_pixels_sha256": _digest(reference),
        "workload": workload,
        "regions": reports, "strength": strength, "no_op": bool(np.array_equal(out, s)),
        "geometry_unchanged": True, "editable_pixels": editable_pixels,
        "gamut_compressed_pixels": compression_pixels,
        "gamut_compressed_fraction": compression_pixels/max(1, editable_pixels),
        "gamut_compression_max_fraction": compression_max,
        "gamut_compression_mean_over_editable": compression_sum/max(1, editable_pixels),
        "protected_pixels_changed": int(np.count_nonzero(np.any(out[protection == 1] != s[protection == 1], axis=-1))),
        "review_reasons": reasons,
        "claim_boundary": ["explicit user-paired surface evidence, not semantic ground truth",
                           "display-relative stops, not physical camera EV or Kelvin",
                           "no XY matching, segmentation, image blur, detail reconstruction or auto approval",
                           "equal-luminance conflicting illumination needs separate evidence; no forced correction",
                           "8-bit sRGB output; no guarantee of zero color difference or zero banding"],
    }

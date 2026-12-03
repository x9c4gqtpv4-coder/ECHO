"""Opt-in display-referred spatial colour residuals, independent of frozen A0.

Paired samples are explicit evidence, never inferred material truth. A plane
cannot reconstruct physical illumination. Confidence is not render opacity.
This module returns review candidates and never approves an image.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from batch_color.color import linear_to_srgb, srgb_to_linear


_Y = np.array([.2126, .7152, .0722], dtype=np.float64)
_CORNERS = np.array([[1., 0., 0.], [1., 1., 0.], [1., 0., 1.], [1., 1., 1.]])


@dataclass(frozen=True)
class SpatialAnchor:
    """Source location in [0,1]^2 and paired LINEAR sRGB sample means."""

    x: float
    y: float
    source_rgb: tuple[float, float, float]
    target_rgb: tuple[float, float, float]
    evidence: str = "unconfirmed"


@dataclass(frozen=True)
class IlluminationField:
    # Rows: constant, x, y. Columns: exposure stops, logR/G, logB/G.
    coefficients: np.ndarray
    sample_xy: np.ndarray
    kind: str
    max_exposure_stops: float
    max_chroma_stops: float
    max_gradient_stops: float
    diagnostics: dict[str, object]


def _limit(value, name, ceiling):
    if isinstance(value, bool) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite scalar")
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= ceiling:
        raise ValueError(f"{name} must be within [0,{ceiling}]")
    return value


def _sample_rgb(value, name):
    rgb = np.asarray(value, dtype=np.float64)
    if rgb.shape != (3,) or not np.all(np.isfinite(rgb)):
        raise ValueError(f"{name} must contain three finite linear sRGB values")
    if np.min(rgb) <= 1e-4 or np.max(rgb) >= .98:
        raise ValueError(f"{name} contains near-black or clipped sample channels")
    return rgb


def _shift(source, target):
    exposure = np.log2((target @ _Y)/(source @ _Y))
    chroma = np.log2(target[[0, 2]]/target[1]) - np.log2(source[[0, 2]]/source[1])
    return np.r_[exposure, chroma]


def _readonly(value):
    result = np.asarray(value, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


def _check_coefficients(coefficients, exposure_limit, chroma_limit, gradient_limit):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (3, 3) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Field coefficients must be finite 3x3")
    corners = _CORNERS @ coefficients
    if np.max(np.abs(corners[:, 0])) > exposure_limit + 1e-8:
        raise ValueError("Field exceeds bounded exposure over the image")
    if np.max(np.abs(corners[:, 1:])) > chroma_limit + 1e-8:
        raise ValueError("Field exceeds bounded chroma over the image")
    if np.max(np.linalg.norm(coefficients[1:], axis=0)) > gradient_limit + 1e-8:
        raise ValueError("Field spatial gradient exceeds bound")


def fit_illumination_field(
    anchors,
    *,
    max_exposure_stops=.75,
    max_chroma_stops=.35,
    max_gradient_stops=.8,
    max_residual_stops=.08,
) -> IlluminationField:
    """Fit a bounded plane from >=3 noncollinear explicitly paired samples.

    Leave-one-out errors are checked when all retained designs have rank 3.
    They test sample consistency, not real-photo correctness or independent
    semantic identity. Exactly three samples have no held-out validation.
    """
    exposure_limit = _limit(max_exposure_stops, "max_exposure_stops", 1.)
    chroma_limit = _limit(max_chroma_stops, "max_chroma_stops", .5)
    gradient_limit = _limit(max_gradient_stops, "max_gradient_stops", 2.)
    residual_limit = _limit(max_residual_stops, "max_residual_stops", .2)
    anchors = tuple(anchors)
    if not 3 <= len(anchors) <= 64:
        raise ValueError("A spatial plane requires 3..64 explicit samples")
    locations, shifts = [], []
    for anchor in anchors:
        if not isinstance(anchor, SpatialAnchor):
            raise ValueError("Expected SpatialAnchor evidence")
        if anchor.evidence not in {"user_paired_surface", "confirmed_same_subject_skin"}:
            raise ValueError("Spatial correction requires explicitly confirmed paired samples")
        xy = np.asarray([anchor.x, anchor.y], dtype=np.float64)
        if not np.all(np.isfinite(xy)) or np.min(xy) < 0 or np.max(xy) > 1:
            raise ValueError("Source sample coordinates must be finite and normalized")
        source = _sample_rgb(anchor.source_rgb, "source_rgb")
        target = _sample_rgb(anchor.target_rgb, "target_rgb")
        locations.append(xy)
        shifts.append(_shift(source, target))
    xy, shifts = np.asarray(locations), np.asarray(shifts)
    design = np.column_stack([np.ones(len(xy)), xy])
    if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 100:
        raise ValueError("Spatial evidence is collinear or ill-conditioned")
    coefficients = np.linalg.lstsq(design, shifts, rcond=None)[0]
    if np.max(np.abs(shifts)) < 1e-12:
        coefficients[:] = 0.
    residual = float(np.max(np.abs(design @ coefficients-shifts)))
    if residual > residual_limit + 1e-10:
        raise ValueError("Paired samples conflict with a continuous low-frequency field")
    _check_coefficients(coefficients, exposure_limit, chroma_limit, gradient_limit)
    held_out = []
    if len(xy) >= 4:
        for index in range(len(xy)):
            keep = np.arange(len(xy)) != index
            if np.linalg.matrix_rank(design[keep]) < 3 or np.linalg.cond(design[keep]) > 100:
                held_out = []
                break
            fit = np.linalg.lstsq(design[keep], shifts[keep], rcond=None)[0]
            held_out.append(float(np.max(np.abs(design[index] @ fit-shifts[index]))))
    loo_error = max(held_out) if held_out else None
    if loo_error is not None and loo_error > residual_limit + 1e-10:
        raise ValueError("Spatial field fails held-out sample consistency")
    return IlluminationField(
        _readonly(coefficients), _readonly(xy), "paired_spatial_plane",
        exposure_limit, chroma_limit, gradient_limit,
        {"schema": "echo-display-illumination-plane-v1", "sample_count": len(xy),
         "fit_max_residual_stops": residual,
         "held_out_validation_available": bool(held_out),
         "leave_one_out_max_residual_stops": loo_error,
         "semantic_identity_verified_by_engine": False,
         "physical_illumination_recovered": False,
         "accepted": False},
    )


def plan_uniform_skin_correction(
    source_linear,
    target_linear,
    *,
    same_subject_confirmed=False,
    max_chroma_stops=.25,
    exposure_stops=0.,
) -> IlluminationField:
    """Uniform skin chroma residual; target luminance does not drive exposure.

    Caller must use comparable, reviewed same-person skin regions, never assume
    that another person's skin is the source person's colour truth. A supplied
    edit mask describes coverage/authority, not pixel classification confidence.
    The optional explicit exposure residual is limited to +/-0.25 display stops.
    """
    if same_subject_confirmed is not True:
        raise ValueError("Skin correction requires confirmed same-subject evidence")
    cap = _limit(max_chroma_stops, "max_chroma_stops", .35)
    exposure = float(exposure_stops)
    if not np.isfinite(exposure) or abs(exposure) > .25:
        raise ValueError("Skin exposure must be explicitly supplied within +/-0.25 stops")
    source, target = _sample_rgb(source_linear, "source_linear"), _sample_rgb(target_linear, "target_linear")
    shift = _shift(source, target)
    raw_chroma = shift[1:]
    # A single scalar shrink preserves the requested chromatic direction.
    scale = min(1., cap/max(float(np.max(np.abs(raw_chroma))), 1e-12))
    coefficients = np.zeros((3, 3), dtype=np.float64)
    coefficients[0] = np.r_[exposure, raw_chroma*scale]
    if np.max(np.abs(coefficients)) < 1e-12:
        coefficients[:] = 0.
    return IlluminationField(
        _readonly(coefficients), _readonly(np.empty((0, 2))), "uniform_same_subject_skin",
        .25, cap, 0.,
        {"schema": "echo-uniform-skin-residual-v1", "bounded": scale < 1.,
         "requested_chroma_stops": raw_chroma.tolist(), "chroma_scale": scale,
         "target_exposure_not_automatically_applied": float(shift[0]),
         "same_subject_confirmed": True, "held_out_validation_available": False,
         "physical_skin_reflectance_recovered": False, "accepted": False},
    )


def _hull(points):
    points = sorted(set(map(tuple, points)))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1]+upper[:-1], dtype=np.float64)


def _mask(values, shape, name):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite and match image dimensions")
    if np.min(values) < 0 or np.max(values) > 1:
        raise ValueError(f"{name} must be within [0,1]")
    return values


def apply_illumination_field(
    rgb,
    edit_mask,
    field: IlluminationField,
    *,
    protected_mask=None,
    strength=1.,
    max_extrapolated_fraction=.25,
    tile_rows=128,
):
    """Apply one field to floating sRGB, with exact outside/locked pixels.

    A failed spatial coverage or display-gamut check withdraws the ENTIRE
    residual. No pixelwise partial rejection islands are painted. Only alpha
    coverage and user protection mix the uniform/continuous transformation.
    Large images are processed in tiles; no resampling or smoothing of RGB.
    """
    source = np.asarray(rgb)
    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 2:
        raise ValueError("Expected an HxWx3 floating sRGB image")
    if not np.issubdtype(source.dtype, np.floating) or not np.all(np.isfinite(source)):
        raise ValueError("sRGB image must contain finite floating values")
    if source.shape[0]*source.shape[1] > 32_000_000:
        raise ValueError("Spatial render exceeds 32 megapixel admission limit")
    if np.min(source) < 0 or np.max(source) > 1:
        raise ValueError("sRGB input must be within [0,1]")
    strength = _limit(strength, "strength", 1.)
    extrapolation_limit = _limit(max_extrapolated_fraction, "max_extrapolated_fraction", 1.)
    if type(tile_rows) is not int or not 1 <= tile_rows <= 1024:
        raise ValueError("tile_rows must be an integer in 1..1024")
    if not isinstance(field, IlluminationField):
        raise ValueError("Expected an IlluminationField plan")
    exposure_limit = _limit(field.max_exposure_stops, "field exposure limit", 1.)
    chroma_limit = _limit(field.max_chroma_stops, "field chroma limit", .5)
    gradient_limit = _limit(field.max_gradient_stops, "field gradient limit", 2.)
    _check_coefficients(field.coefficients, exposure_limit, chroma_limit, gradient_limit)
    if field.kind not in {"paired_spatial_plane", "uniform_same_subject_skin"}:
        raise ValueError("Unsupported field kind")
    locations = np.asarray(field.sample_xy)
    if field.kind == "paired_spatial_plane":
        if locations.ndim != 2 or locations.shape[1] != 2 or not 3 <= len(locations) <= 64:
            raise ValueError("Spatial field needs 3..64 paired locations")
        if not np.all(np.isfinite(locations)) or np.min(locations) < 0 or np.max(locations) > 1:
            raise ValueError("Invalid spatial locations")
        hull = _hull(locations)
        if len(hull) < 3:
            raise ValueError("Spatial field coverage is degenerate")
    else:
        if exposure_limit > .25 or chroma_limit > .35 or gradient_limit != 0.:
            raise ValueError("Uniform skin field cannot expand its kind-specific residual limits")
        if np.any(field.coefficients[1:] != 0) or field.diagnostics.get("same_subject_confirmed") is not True:
            raise ValueError("Uniform skin field requires explicit same-subject evidence and no spatial gradients")
        hull = None
    mask = _mask(edit_mask, source.shape[:2], "edit_mask")
    protected = np.zeros_like(mask) if protected_mask is None else _mask(protected_mask, mask.shape, "protected_mask")
    effective = mask*(1.-protected)
    active = effective > 0
    total = int(np.count_nonzero(active))
    report = {"kind": field.kind, "accepted": False, "quality_status": "review",
              "applied": False, "reasons": [], "protected_changed_pixels": 0,
              "authorized_pixels": total, "extrapolated_fraction": 0.,
              "gamut_compressed_pixels": 0, "strength": strength,
              "fit": field.diagnostics, "coefficients": field.coefficients.tolist()}
    if not total or strength == 0 or np.max(np.abs(field.coefficients)) < 1e-12:
        report["reasons"] = ["IDENTITY_OR_NO_AUTHORIZED_PIXELS"]
        return source.copy(), report
    height, width = mask.shape
    x = np.linspace(0., 1., width)[None, :]
    if hull is not None:
        outside = 0
        for start in range(0, height, tile_rows):
            stop = min(start+tile_rows, height)
            y = (np.arange(start, stop)/(height-1))[:, None]
            inside = np.ones((stop-start, width), dtype=bool)
            for a, b in zip(hull, np.roll(hull, -1, axis=0)):
                inside &= (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]) >= -1e-10
            outside += int(np.count_nonzero(active[start:stop] & ~inside))
        report["extrapolated_fraction"] = outside/total
        if outside/total > extrapolation_limit:
            report.update(quality_status="limited", reasons=["SPATIAL_EXTRAPOLATION"])
            return source.copy(), report
    output = source.copy()
    coefficients = field.coefficients*strength
    for start in range(0, height, tile_rows):
        stop = min(start+tile_rows, height)
        y = (np.arange(start, stop)/(height-1))[:, None]
        values = coefficients[0]+x[..., None]*coefficients[1]+y[..., None]*coefficients[2]
        linear = srgb_to_linear(source[start:stop]).astype(np.float64)
        luminance = linear @ _Y
        shifted = linear*np.exp2(np.stack([values[..., 1], np.zeros_like(values[..., 0]), values[..., 2]], axis=-1))
        shifted_y = shifted @ _Y
        shifted *= np.divide(luminance, shifted_y, out=np.ones_like(luminance), where=shifted_y > 1e-15)[..., None]
        shifted *= np.exp2(values[..., 0])[..., None]
        target_y = luminance*np.exp2(values[..., 0])
        tile_active = active[start:stop]
        if np.any((target_y > 1.+1e-7) & tile_active):
            report.update(applied=False, quality_status="limited", reasons=["EXPOSURE_OUT_OF_DISPLAY_GAMUT"])
            return source.copy(), report
        # Compress only chroma toward its equal-luminance neutral point.
        excess = np.max(shifted, axis=-1)-target_y
        factor = np.minimum(1., np.divide(np.maximum(0., 1.-target_y), excess, out=np.ones_like(excess), where=excess > 1e-15))
        report["gamut_compressed_pixels"] += int(np.count_nonzero((factor < 1.-1e-7) & tile_active))
        shifted = target_y[..., None]+factor[..., None]*(shifted-target_y[..., None])
        result = linear + effective[start:stop, :, None]*(shifted-linear)
        rendered = np.clip(linear_to_srgb(result), 0., 1.).astype(source.dtype)
        rendered[~tile_active] = source[start:stop][~tile_active]
        output[start:stop] = rendered
    report["applied"] = True
    if report["gamut_compressed_pixels"]:
        report["reasons"].append("CHROMA_COMPRESSED_TO_DISPLAY_GAMUT")
    return output, report

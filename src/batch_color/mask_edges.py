"""Image-bound trimaps and bounded CPU alpha matting, independent of color paths.

A segmentation probability is a proposal, NOT optical opacity or reviewed truth.
This module deliberately never assigns semantic approval from numerical checks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass(frozen=True)
class EdgeConfig:
    band: int = 8
    tile: int = 160
    overlap: int = 32
    context: int = 40
    max_context: int = 120
    maxiter: int = 600
    max_solve_pixels: int = 30_000_000

    def validate(self):
        for key, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.band > 64 or not 32 <= self.tile <= 256:
            raise ValueError("band must be <=64; tile must be 32..256")
        if self.overlap >= self.tile or not self.context <= self.max_context <= 256:
            raise ValueError("Invalid overlap/context limits")
        if self.maxiter > 2000 or self.max_solve_pixels > 200_000_000:
            raise ValueError("Requested resource budget exceeds safety limits")


def checked_alpha(value, shape: tuple[int, int], name="mask") -> np.ndarray:
    a = np.asarray(value)
    if a.shape != shape or a.ndim != 2:
        raise ValueError(f"{name}: exact canonical geometry {shape} required, got {a.shape}")
    if a.dtype.kind not in "fiu" or not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: finite numeric alpha required")
    if np.any(a < 0) or np.any(a > 1):
        raise ValueError(f"{name}: alpha must be explicitly normalized to [0,1]")
    return a.astype(np.float32, copy=True)


def checked_rgb(value) -> np.ndarray:
    a = np.asarray(value)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 3:
        raise ValueError("RGB must have shape [H,W,3], with H,W >=3")
    if a.dtype.kind not in "fiu" or not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a > 1):
        raise ValueError("RGB must be finite and explicitly normalized to [0,1]")
    return a.astype(np.float32, copy=False)


def load_alpha(path: str | Path, size: tuple[int, int]) -> np.ndarray:
    """Only lossless unsigned gray PNG, 8 or 16 bit; never silently resize/RGB->L."""
    with Image.open(path) as raw:
        if raw.format != "PNG" or raw.n_frames != 1:
            raise ValueError("Mask must be a single-frame grayscale PNG")
        raw.load()
        if "transparency" in raw.info:
            raise ValueError("Mask PNG must not contain a separate transparency channel/key")
        im = ImageOps.exif_transpose(raw)
        if im.size != size:
            raise ValueError(f"Mask size {im.size} differs from oriented image size {size}")
        if im.mode == "L":
            result = np.asarray(im, dtype=np.float32) / 255.0
        elif im.mode in ("I;16", "I;16L", "I;16B", "I"):
            # Check the PNG IHDR, not Pillow's promoted integer dtype.
            with Path(path).open("rb") as handle:
                header = handle.read(26)
            if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes([16, 0]):
                raise ValueError("Only unsigned 16-bit grayscale PNG is supported")
            result = np.asarray(im, dtype=np.float32) / 65535.0
        else:
            raise ValueError(f"Mask mode {im.mode} is not explicit grayscale alpha")
    return checked_alpha(result, (size[1], size[0]))


def canonical_pixel_hash(image: Image.Image) -> str:
    h = hashlib.sha256()
    h.update(f"RGB8:{image.width}x{image.height}:".encode())
    h.update(image.convert("RGB").tobytes())
    return h.hexdigest()


def _erode(a: np.ndarray, radius: int) -> np.ndarray:
    # Edge replication: a foreground object may legitimately touch the frame.
    return np.asarray(Image.fromarray(a.astype(np.uint8) * 255).filter(
        ImageFilter.MinFilter(2 * radius + 1))) == 255


def _binary_override(value, shape, name):
    if value is None:
        return np.zeros(shape, dtype=bool)
    a = checked_alpha(value, shape, name)
    if not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name}: use hard black/white marks, not feathered strokes")
    return a == 1


def make_trimap(prior, *, band=8, sure_foreground=None, sure_background=None,
                unknown=None) -> np.ndarray:
    if type(band) is not int or not 1 <= band <= 64:
        raise ValueError("band must be an integer in 1..64 original-image pixels")
    raw = np.asarray(prior)
    if raw.ndim != 2:
        raise ValueError("prior must be a 2D alpha/probability proposal")
    a = checked_alpha(raw, raw.shape, "prior")
    fg = _binary_override(sure_foreground, a.shape, "sure_foreground")
    bg = _binary_override(sure_background, a.shape, "sure_background")
    uncertain = _binary_override(unknown, a.shape, "unknown")
    if np.any((fg & bg) | (fg & uncertain) | (bg & uncertain)):
        raise ValueError("Correction marks conflict")
    a[fg], a[bg] = 1.0, 0.0
    trimap = np.full(a.shape, .5, dtype=np.float32)
    trimap[_erode(a <= .02, band)] = 0
    trimap[_erode(a >= .98, band)] = 1
    trimap[fg], trimap[bg], trimap[uncertain] = 1, 0, .5
    return trimap


def normalize_trimap(value, shape):
    a = checked_alpha(value, shape, "trimap")
    # PNG 128/255 is intentionally unknown. Only exact 0 and 1 constrain the solve.
    return np.where(a == 0, 0, np.where(a == 1, 1, .5)).astype(np.float32)


def _matting_solver():
    try:
        from pymatting import estimate_alpha_cf
    except ImportError as e:
        raise RuntimeError("CPU matting is not installed. Install the 'matting' extra explicitly; no runtime downloads.") from e
    return estimate_alpha_cf


def refine_alpha(rgb, trimap, config=EdgeConfig(), *, _solver=None):
    """Solve overlapping ORIGINAL-resolution patches; unresolved pixels remain flagged.

    Resource/solver failure returns an explicitly blocked diagnostic result, never a
    silently feathered 'success'. Only trimap unknown pixels can change.
    """
    config.validate()
    rgb = checked_rgb(rgb)
    t = normalize_trimap(trimap, rgb.shape[:2])
    unknown = t == .5
    if not np.any(t == 0) or not np.any(t == 1):
        raise ValueError("Trimap needs known foreground AND known background")
    started = time.monotonic()
    total = np.zeros(t.shape, dtype=np.float32)
    squared = np.zeros(t.shape, dtype=np.float32)
    weights = np.zeros(t.shape, dtype=np.float32)
    low_contrast = np.zeros(t.shape, dtype=bool)
    errors, tiles, cost = [], 0, 0
    solver = (_solver or _matting_solver()) if unknown.any() else None
    height, width = t.shape
    stride = config.tile - config.overlap
    exhausted = False
    for y in range(0, height, stride):
        if exhausted:
            break
        for x in range(0, width, stride):
            y2, x2 = min(y + config.tile, height), min(x + config.tile, width)
            u = unknown[y:y2, x:x2]
            if not u.any():
                continue
            radius = config.context
            while True:
                ya, xa = max(0, y-radius), max(0, x-radius)
                yb, xb = min(height, y2+radius), min(width, x2+radius)
                patch_t = t[ya:yb, xa:xb]
                both = np.any(patch_t == 0) and np.any(patch_t == 1)
                if both or radius >= config.max_context:
                    break
                radius = min(config.max_context, radius * 2)
            box = [x, y, x2, y2]
            if not both:
                errors.append({"box": box, "reason": "missing_fg_or_bg_context"})
                continue
            cost += patch_t.size
            if cost > config.max_solve_pixels:
                errors.append({"box": box, "reason": "solve_budget_exceeded"})
                exhausted = True
                break
            patch_rgb = rgb[ya:yb, xa:xb].astype(np.float64)
            try:
                result = solver(patch_rgb, patch_t.astype(np.float64),
                                cg_kwargs={"maxiter": config.maxiter, "rtol": 1e-6})
                result = checked_alpha(result, patch_t.shape, "solver alpha")
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                errors.append({"box": box, "reason": "solver_failed", "type": type(e).__name__})
                continue
            tiles += 1
            local = result[y-ya:y2-ya, x-xa:x2-xa]
            wy = np.minimum(np.arange(y2-y)+1, np.arange(y2-y, 0, -1))
            wx = np.minimum(np.arange(x2-x)+1, np.arange(x2-x, 0, -1))
            blend = np.minimum(wy[:, None], wx[None, :]).astype(np.float32) * u
            total[y:y2, x:x2] += local * blend
            squared[y:y2, x:x2] += local**2 * blend
            weights[y:y2, x:x2] += blend
            # Diagnostic only: local foreground/background color overlap is ambiguous.
            fcol = np.median(patch_rgb[patch_t == 1], axis=0)
            bcol = np.median(patch_rgb[patch_t == 0], axis=0)
            if np.linalg.norm(fcol-bcol) < .04:
                low_contrast[y:y2, x:x2] |= u
    resolved = unknown & (weights > 0)
    alpha = t.copy()
    alpha[resolved] = total[resolved] / weights[resolved]
    variance = np.zeros_like(t)
    variance[resolved] = np.maximum(0, squared[resolved]/weights[resolved] - alpha[resolved]**2)
    disagreement = np.sqrt(variance)
    unresolved = unknown & ~resolved
    warnings, blocking_errors = [], []
    for error in errors:
        ex0, ey0, ex1, ey1 = error["box"]
        # A context-less redundant overlap patch is not an unresolved pixel.
        # Retain the warning, but use the independently solved overlapping patch.
        if (error["reason"] == "missing_fg_or_bg_context"
                and not unresolved[ey0:ey1, ex0:ex1].any()):
            warnings.append({**error, "recovery": "all_unknown_pixels_solved_in_overlapping_patches"})
        else:
            blocking_errors.append(error)
    # Risk map does not claim that a zero-risk area is semantically correct.
    risk = np.maximum(low_contrast.astype(np.float32) * .5, np.clip(disagreement * 5, 0, 1))
    risk[unresolved] = 1
    reasons = ["semantic_alignment_requires_review"]
    if not unknown.any():
        reasons.append("no_unknown_band_no_boundary_estimation")
    if low_contrast.any():
        reasons.append("low_local_fg_bg_contrast")
    if np.any(disagreement > .08):
        reasons.append("overlapping_patch_disagreement")
    if warnings:
        reasons.append("redundant_contextless_patches_covered_by_overlap")
    if unresolved.any() or blocking_errors:
        reasons.append("incomplete_or_failed_patch_solve")
    report = {
        "schema": "echo.mask-edges.v1", "status": "review", "accepted": False,
        "quality_status": "blocked" if unresolved.any() or blocking_errors else "review",
        "semantic_alignment": "unverified", "config": asdict(config),
        "solver": "pymatting.estimate_alpha_cf" if _solver is None else "injected_test_solver",
        "pymatting_version": version("pymatting") if _solver is None and solver else None,
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "geometry": {"width": width, "height": height}, "resized": False,
        "unknown_pixels": int(unknown.sum()), "unresolved_pixels": int(unresolved.sum()),
        "known_pixels_changed": int(np.count_nonzero(alpha[~unknown] != t[~unknown])),
        "solved_tiles": tiles, "solve_pixels": cost,
        "overlap_disagreement_max": float(disagreement.max()),
        "low_contrast_unknown_pixels": int(low_contrast.sum()),
        "review_reasons": reasons, "patch_errors": blocking_errors, "patch_warnings": warnings,
        "elapsed_seconds": round(time.monotonic()-started, 3),
    }
    return alpha, risk, report


def composite_linear_delta(original, alpha, foreground, background,
                           foreground_target, background_target, *, protect=None):
    """Optional composition primitive, NOT an F/B estimator or an automatic guarantee.

    All RGB inputs are *linear-light*. F/B must be estimated/reviewed separately.
    Add deltas to original rather than reconstructing it: identity remains exact.
    Does not clip silently; caller must inspect out-of-gamut values before encoding.
    """
    original = checked_rgb(original)
    shape = original.shape[:2]
    alpha = checked_alpha(alpha, shape)
    layers = [checked_rgb(v) for v in (foreground, background, foreground_target, background_target)]
    if any(v.shape != original.shape for v in layers):
        raise ValueError("All layer geometries must match the original")
    f, b, ft, bt = layers
    delta = alpha[..., None] * (ft-f) + (1-alpha[..., None]) * (bt-b)
    if protect is not None:
        p = checked_alpha(protect, shape, "protection")
        delta *= (1-p[..., None])
    return original + delta

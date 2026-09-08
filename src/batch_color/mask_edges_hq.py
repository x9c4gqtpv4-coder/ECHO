"""Budgeted, component-complete closed-form matting at original resolution.

This is an optional edge estimator, not semantic segmentation or an approval
system.  Unknown components are never cut into averaged tiles.  If their full
context cannot fit the explicit budget, they remain unresolved and BLOCKED.
The independent numerical perturbation is diagnostic; it is never averaged
into the primary alpha or presented as ground-truth edge accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import platform
from pathlib import Path
import time

import numpy as np

from .color import srgb_to_linear
from .mask_edges import checked_alpha, checked_rgb, normalize_trimap


_SAFE_SOLVER_DETAIL_CODES = frozenset({
    "bounded_preconditioner_capacity_exceeded",
    "preconditioner_factorization_failed",
    "iterative_solver_did_not_converge",
})


class _HQSolverError(RuntimeError):
    """Stable, non-sensitive failure detail; never includes upstream text."""

    def __init__(self, detail_code):
        if detail_code not in _SAFE_SOLVER_DETAIL_CODES:
            raise ValueError("Unsupported HQ solver detail code")
        self.detail_code = detail_code
        super().__init__("HQ edge solver could not complete within its declared numerical/resource contract")


def _safe_error_detail(error):
    detail = getattr(error, "detail_code", None)
    return detail if isinstance(detail, str) and detail in _SAFE_SOLVER_DETAIL_CODES else None


@dataclass(frozen=True)
class HQEdgeConfig:
    context: int = 12
    max_context: int = 96
    maxiter: int = 1200
    max_patch_pixels: int = 900_000
    max_solve_pixels: int = 3_000_000
    max_estimated_memory_mb: int = 1024
    max_image_pixels: int = 25_000_000
    max_components: int = 2048
    solver_backend: str = "cf"
    sparse_preconditioner: str = "jacobi"
    max_unknown_pixels: int = 500_000
    max_solve_unknown_pixels: int = 1_000_000
    solver_space: str = "srgb"
    epsilon: float = 1e-7
    stability_check: bool = True
    stability_threshold: float = .05
    local_contrast_threshold: float = .04
    local_seed_radius: int = 64
    seed_k: int = 3

    def validate(self):
        limits = {
            "context": (2, 256), "max_context": (2, 512),
            "maxiter": (1, 2500), "max_patch_pixels": (1, 2_000_000),
            "max_solve_pixels": (1, 20_000_000),
            "max_estimated_memory_mb": (32, 4096),
            "max_image_pixels": (9, 40_000_000),
            "max_unknown_pixels": (1, 2_000_000),
            "max_solve_unknown_pixels": (1, 20_000_000),
            "max_components": (1, 8192), "local_seed_radius": (1, 512),
            "seed_k": (1, 8),
        }
        for key, (lo, hi) in limits.items():
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{key} must be an integer in {lo}..{hi}")
        if self.context > self.max_context:
            raise ValueError("context cannot exceed max_context")
        if self.solver_space not in ("srgb", "linear"):
            raise ValueError("solver_space must be 'srgb' or 'linear'; no automatic guess")
        if self.solver_backend not in ("cf", "sparse_cf"):
            raise ValueError("solver_backend must be 'cf' or 'sparse_cf'; no automatic fallback")
        if self.sparse_preconditioner not in ("jacobi", "ichol"):
            raise ValueError("sparse_preconditioner must be 'jacobi' or bounded 'ichol'")
        if type(self.stability_check) is not bool:
            raise ValueError("stability_check must be boolean")
        for key, lo, hi in (("epsilon", 1e-9, 1e-5),
                            ("stability_threshold", 1e-4, .5),
                            ("local_contrast_threshold", 1e-4, .5)):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a finite number in {lo}..{hi}")
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} must be a finite number in {lo}..{hi}")


def _scipy_tools():
    try:
        from scipy import ndimage
        from scipy.spatial import cKDTree
    except ImportError as e:
        raise RuntimeError("HQ matting requires the explicitly installed 'matting' extra; no runtime downloads") from e
    return ndimage, cKDTree


def _solver_factory():
    try:
        from pymatting import estimate_alpha_cf
    except ImportError as e:
        raise RuntimeError("HQ matting requires the explicitly installed 'matting' extra; no runtime downloads") from e
    return estimate_alpha_cf


def _bounded_cf_preconditioner(unknown_pixels, diagnostics, *, _ichol=None):
    """Preserve CF equation/default ichol policy, but never its 4 GB capacity.

    The discard and finite shift list match PyMatting 1.1.15's defaults.  Shifts
    alter only the preconditioner; neither Laplacian epsilon nor CG tolerance
    is changed. A capacity failure propagates to the blocked HQ result.
    """
    capacity = min(128*unknown_pixels, 16_000_000)
    shifts = [0.0, 1e-4, 1e-3, 1e-2, .1, .5, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
    diagnostics.update({"preconditioner": "bounded_ichol", "factor_nnz_capacity": capacity,
        "factor_capacity_bytes": 16*capacity, "factor_actual_nnz": None,
        "preconditioner_executed": False, "unconstrained_alpha_diagnostics_available": False})

    def preconditioner(matrix):
        started = time.monotonic()
        if _ichol is None:
            try:
                import importlib
                module = importlib.import_module("pymatting.preconditioner.ichol")
            except ImportError as e:
                raise RuntimeError("Bounded CF preconditioning requires the explicitly installed matting extra") from e
            ichol = module.ichol
            identity = {"implementation": "pymatting.preconditioner.ichol.ichol",
                "pymatting_version": _package_version("pymatting"),
                "source_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
        else:
            ichol = _ichol
            identity = {"implementation": "injected_test_ichol", "pymatting_version": None}
        diagnostics["preconditioner_identity"] = {**identity, "discard_threshold": 1e-4,
            "allowed_diagonal_shifts": shifts, "actual_shift": None,
            "actual_shift_not_exposed_by_upstream": True,
            "shifts_modify_preconditioner_not_equation": True}
        try:
            factor = ichol(matrix, max_nnz=capacity, discard_threshold=1e-4, shifts=shifts)
        except ValueError as error:
            detail = ("bounded_preconditioner_capacity_exceeded" if "max_nnz" in str(error)
                      else "preconditioner_factorization_failed")
            raise _HQSolverError(detail) from None
        actual = int(len(factor.Ltuple[0]))
        if actual > capacity:
            raise _HQSolverError("bounded_preconditioner_capacity_exceeded")
        diagnostics.update({"factor_actual_nnz": actual, "preconditioner_executed": True,
                            "preconditioner_seconds": time.monotonic()-started})
        return factor
    return preconditioner


def _sparse_tools():
    from .mask_edges_sparse import (SparseCFBudget, estimate_alpha_sparse_cf,
                                    estimate_sparse_resources)
    return SparseCFBudget, estimate_alpha_sparse_cf, estimate_sparse_resources


def _package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _padded_box(box, padding, shape):
    x0, y0, x1, y1 = box
    h, w = shape
    return (max(0, x0-padding), max(0, y0-padding),
            min(w, x1+padding), min(h, y1+padding))


def _box_union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _slices(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def _component_plans(t, unknown, labels, boxes, config):
    """ROI closure includes every unknown component touched by that ROI.

    Future plans can absorb earlier plans, so NO solve is done until planning
    is complete.  Overlapping context made solely of known pixels is harmless;
    an unknown component may belong to exactly one eventual solve domain.
    """
    plans = []
    assigned = set()
    for seed in sorted(boxes):
        if seed in assigned:
            continue
        ids, radius = {seed}, config.context
        while True:
            box = _padded_box(_box_union([boxes[i] for i in ids]), radius, t.shape)
            sl = _slices(box)
            hit = set(int(v) for v in np.unique(labels[sl][unknown[sl]]))
            hit.discard(0)
            merged = ids | hit
            retained = []
            for earlier in plans:
                if earlier["ids"] & merged:
                    merged |= earlier["ids"]
                    radius = max(radius, earlier["context"])
                else:
                    retained.append(earlier)
            plans = retained
            if merged != ids:
                ids = merged
                continue
            patch = t[sl]
            both = bool(np.any(patch == 0) and np.any(patch == 1))
            if not both and radius < config.max_context:
                radius = min(config.max_context, radius*2)
                continue
            plans.append({"ids": ids, "box": box, "context": radius,
                          "has_fg_and_bg": both})
            assigned |= ids
            break
    return sorted(plans, key=lambda p: (p["box"][1], p["box"][0]))


def _estimate_working_bytes(image_pixels, patch_pixels):
    # At radius=1 the upstream CF implementation first allocates ~400 B / ROI
    # pixel (25 float64 values + 25 int64 indices), even for a narrow trimap.
    # Sparse slicing, solver/preconditioner, conversion, diagnostics and full
    # image buffers require more. This conservative admission estimate is NOT
    # a measured process peak and cannot guarantee an OS-level memory ceiling.
    return int(image_pixels*48 + patch_pixels*1280 + 32*1024*1024)


def _local_evidence(rgb, t, unknown, config, ndimage, tree_class):
    """Spatially local F/B color evidence, not patch-wide color medians.

    RGB contrast is measured in declared encoded sRGB input units for both
    solver modes.  It is neither Delta E nor a semantic-confidence estimate.
    Only known-class boundary samples are used; bounded deterministic sampling
    is disclosed when necessary.  Missing nearby seeds is its own risk.
    """
    shape = t.shape
    risk = np.zeros(shape, np.float32)
    low, distant = np.zeros(shape, bool), np.zeros(shape, bool)
    points = np.column_stack(np.nonzero(unknown))
    trees, seed_colors, sampled_counts = [], [], []
    for value in (1, 0):
        known = t == value
        boundary = known & ~ndimage.binary_erosion(
            known, structure=np.ones((3, 3), bool), border_value=1)
        seeds = np.column_stack(np.nonzero(boundary))
        if not len(seeds):
            seeds = np.column_stack(np.nonzero(known))
        original_count = len(seeds)
        if original_count > 120_000:
            seeds = seeds[np.linspace(0, original_count-1, 120_000, dtype=np.int64)]
        sampled_counts.append({"available": original_count, "used": len(seeds)})
        trees.append(tree_class(seeds))
        seed_colors.append(rgb[seeds[:, 0], seeds[:, 1]])
    contrasts, radii = [], []
    for start in range(0, len(points), 32_768):
        p = points[start:start+32_768]
        colors, distances = [], []
        for tree, seed_color in zip(trees, seed_colors):
            k = min(config.seed_k, tree.n)
            distance, index = tree.query(p, k=k, workers=1)
            if k == 1:
                distance, index = distance[:, None], index[:, None]
            colors.append(seed_color[index])
            distances.append(distance[:, 0])
        # Minimum pair distance catches overlapping F/B evidence hidden by a
        # patch median; this is intentionally conservative and review-only.
        separation = np.min(np.linalg.norm(
            colors[0][:, :, None, :] - colors[1][:, None, :, :], axis=-1), axis=(1, 2))
        reach = np.maximum(distances[0], distances[1])
        is_low = separation < config.local_contrast_threshold
        is_distant = reach > config.local_seed_radius
        yy, xx = p[:, 0], p[:, 1]
        low[yy, xx], distant[yy, xx] = is_low, is_distant
        risk[yy, xx] = np.maximum(is_low.astype(np.float32)*.6,
                                 is_distant.astype(np.float32)*.7)
        contrasts.append(separation)
        radii.append(reach)
    contrasts, radii = np.concatenate(contrasts), np.concatenate(radii)
    return risk, low, distant, {
        "method": "spatial_nearest_known_boundary_samples_min_pair_rgb_distance",
        "color_space": "encoded_srgb", "semantic_confidence": False,
        "contrast_min": float(np.min(contrasts)),
        "contrast_p05": float(np.quantile(contrasts, .05)),
        "seed_radius_max": float(np.max(radii)),
        "foreground_samples": sampled_counts[0], "background_samples": sampled_counts[1],
    }


def refine_alpha_hq(rgb, trimap, config=HQEdgeConfig(), *, _solver=None):
    """Return ``(alpha, risk, review_report)``; never approve an inferred mask.

    Format/geometry/configuration errors and an unaffordable base image working
    set raise ValueError before allocating result buffers. Per-solve exhaustion,
    missing context and numerical failures return blocked diagnostics without a
    silent algorithm fallback. Unknown pixels in a failed component stay 0.5.
    A completed solve is still unreviewed, not proof of semantic alignment.
    ``_solver`` exists only for deterministic tests and is named in the report.
    """
    config.validate()
    raw_rgb = np.asarray(rgb)
    if raw_rgb.ndim != 3 or raw_rgb.shape[2] != 3 or min(raw_rgb.shape[:2]) < 3:
        raise ValueError("RGB must have shape [H,W,3], with H,W >=3")
    image_pixels = raw_rgb.shape[0]*raw_rgb.shape[1]
    if image_pixels > config.max_image_pixels:
        raise ValueError("Image exceeds HQ max_image_pixels; use an explicitly reviewed crop, not implicit resizing")
    if _estimate_working_bytes(image_pixels, 0) > config.max_estimated_memory_mb*1024*1024:
        raise ValueError("Base HQ image working-set estimate exceeds memory budget before result allocation")
    rgb = checked_rgb(raw_rgb)
    t = normalize_trimap(trimap, rgb.shape[:2])
    unknown = t == .5
    alpha, risk = t.copy(), np.zeros(t.shape, np.float32)
    resolved = np.zeros(t.shape, bool)
    low, distant = np.zeros(t.shape, bool), np.zeros(t.shape, bool)
    stability_delta = np.zeros(t.shape, np.float32)
    stability_compared = np.zeros(t.shape, bool)
    errors, warnings, plan_records = [], [], []
    started = time.monotonic()
    component_count = solved_regions = solver_calls = cost = unknown_cost = 0
    raw_clipping_regions = 0
    peak_estimate = _estimate_working_bytes(t.size, 0)
    reasons = ["semantic_alignment_requires_review", "risk_is_diagnostic_not_semantic_confidence"]
    if not np.any(t == 0) or not np.any(t == 1):
        errors.append({"box": [0, 0, t.shape[1], t.shape[0]],
                       "reason": "missing_known_foreground_or_background"})
    elif not unknown.any():
        reasons.append("no_unknown_band_no_boundary_estimation")
    else:
        ndimage, tree_class = _scipy_tools()
        # CF radius=1 couples unknown pixels within Chebyshev distance 2.
        # Labeling a one-pixel dilation conservatively also joins distance 3;
        # it may enlarge a domain but cannot accidentally sever this coupling.
        labels, component_count = ndimage.label(
            ndimage.binary_dilation(unknown, structure=np.ones((3, 3), bool)),
            structure=np.ones((3, 3), bool))
        if component_count > config.max_components:
            errors.append({"box": [0, 0, t.shape[1], t.shape[0]],
                           "reason": "component_count_budget_exceeded", "count": int(component_count)})
        else:
            boxes = {}
            for component, sl in enumerate(ndimage.find_objects(labels), 1):
                if sl is not None:
                    boxes[component] = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
            plans = _component_plans(t, unknown, labels, boxes, config)
            solver = None
            sparse_budget = sparse_solver = sparse_resources = None
            if config.solver_backend == "sparse_cf":
                budget_class, sparse_solver, sparse_resources = _sparse_tools()
                sparse_budget = budget_class(max_image_pixels=config.max_image_pixels,
                    max_unknown_pixels=config.max_unknown_pixels,
                    max_estimated_memory_mb=config.max_estimated_memory_mb,
                    preconditioner=config.sparse_preconditioner)
            for index, plan in enumerate(plans):
                box, sl = plan["box"], _slices(plan["box"])
                patch_t = t[sl]
                own_unknown = unknown[sl]
                pixels = patch_t.size
                unknown_pixels = int(own_unknown.sum())
                cf_factor_capacity = min(128*unknown_pixels, 16_000_000)
                estimate = (_estimate_working_bytes(t.size, pixels) + 16*cf_factor_capacity
                            if config.solver_backend == "cf" else None)
                record = {"index": index, "box": list(box), "context": plan["context"],
                          "component_count": len(plan["ids"]), "unknown_pixels": unknown_pixels,
                          "patch_pixels": int(pixels), "estimated_working_bytes": estimate,
                          "status": "blocked", "solver_diagnostics": {}}
                plan_records.append(record)
                if config.solver_backend == "cf":
                    record["cf_factor_nnz_capacity"] = cf_factor_capacity
                    record["cf_factor_capacity_bytes"] = 16*cf_factor_capacity
                reason = None
                if not plan["has_fg_and_bg"]:
                    reason = "missing_fg_or_bg_context"
                elif config.solver_backend == "cf":
                    if pixels > config.max_patch_pixels:
                        reason = "complete_component_patch_pixel_budget_exceeded"
                    elif estimate > config.max_estimated_memory_mb*1024*1024:
                        reason = "estimated_working_memory_budget_exceeded"
                    elif cost + pixels*(2 if config.stability_check else 1) > config.max_solve_pixels:
                        reason = "cumulative_solve_pixel_budget_exceeded"
                else:
                    try:
                        resources = sparse_resources(patch_t, budget=sparse_budget)
                        record["sparse_resource_estimate"] = resources
                        estimate = _estimate_working_bytes(t.size, 0) + resources["additional_working_bytes"]
                        record["estimated_working_bytes"] = estimate
                        if estimate > config.max_estimated_memory_mb*1024*1024:
                            reason = "estimated_working_memory_budget_exceeded"
                        elif unknown_cost + unknown_pixels*(2 if config.stability_check else 1) > config.max_solve_unknown_pixels:
                            reason = "cumulative_unknown_solve_pixel_budget_exceeded"
                    except (ValueError, RuntimeError, MemoryError) as e:
                        reason = "sparse_resource_admission_failed"
                        record["resource_error_type"] = type(e).__name__
                if reason:
                    errors.append({"box": list(box), "reason": reason})
                    record["reason"] = reason
                    continue
                # Plans include every unknown component touched by their ROI.
                # Thus unknown domains are disjoint even if known context overlaps.
                if np.any(resolved[sl] & own_unknown):
                    raise RuntimeError("Internal HQ planning error: an unknown domain would be solved twice")
                peak_estimate = max(peak_estimate, estimate)
                if solver is None:
                    solver = (_solver if _solver is not None else
                              sparse_solver if config.solver_backend == "sparse_cf" else _solver_factory())
                patch_rgb = rgb[sl]
                solver_rgb = (srgb_to_linear(patch_rgb) if config.solver_space == "linear"
                              else patch_rgb)
                # The sparse assembler does per-window float64 arithmetic; do
                # not duplicate a 4K RGB ROI as a full float64 array first.
                if config.solver_backend == "cf":
                    solver_rgb = solver_rgb.astype(np.float64)
                    solver_t = patch_t.astype(np.float64)
                else:
                    # A private float32 trimap keeps a backend from mutating the
                    # image-wide constraint array, without a float64 full copy.
                    solver_t = patch_t.copy()

                def solve(epsilon, pass_name):
                    nonlocal cost, unknown_cost, solver_calls
                    cost += pixels
                    unknown_cost += unknown_pixels
                    solver_calls += 1
                    kwargs = {"laplacian_kwargs": {"epsilon": epsilon, "radius": 1},
                              "cg_kwargs": {"maxiter": config.maxiter, "rtol": 1e-7}}
                    if config.solver_backend == "sparse_cf":
                        kwargs["budget"] = sparse_budget
                        if _solver is None:
                            candidate, solver_report = solver(solver_rgb, solver_t, return_report=True, **kwargs)
                            record["solver_diagnostics"][pass_name] = solver_report
                        else:
                            candidate = solver(solver_rgb, solver_t, **kwargs)
                    else:
                        diagnostics = {}
                        record["solver_diagnostics"][pass_name] = diagnostics
                        kwargs["preconditioner"] = _bounded_cf_preconditioner(unknown_pixels, diagnostics)
                        candidate = solver(solver_rgb, solver_t, **kwargs)
                    candidate = checked_alpha(candidate, patch_t.shape, "HQ solver alpha")
                    if np.any(np.abs(candidate[~own_unknown]-patch_t[~own_unknown]) > 1e-6):
                        raise ValueError("Solver altered fixed trimap constraints")
                    candidate[~own_unknown] = patch_t[~own_unknown]
                    return candidate

                try:
                    candidate = solve(config.epsilon, "primary")
                except (ValueError, RuntimeError, np.linalg.LinAlgError, MemoryError) as e:
                    errors.append({"box": list(box), "reason": "solver_failed",
                                   "type": type(e).__name__, "detail_code": _safe_error_detail(e)})
                    record["reason"] = "solver_failed"
                    record["detail_code"] = _safe_error_detail(e)
                    continue
                # Risk diagnostics are mandatory in HQ: failure is not converted
                # into a zero-risk map or a completed component.
                try:
                    local_risk, local_low, local_distant, evidence = _local_evidence(
                        patch_rgb, patch_t, own_unknown, config, ndimage, tree_class)
                    record["local_evidence"] = evidence
                    risk[sl] = np.maximum(risk[sl], local_risk)
                    low[sl] |= local_low
                    distant[sl] |= local_distant
                except (ValueError, RuntimeError, MemoryError) as e:
                    errors.append({"box": list(box), "reason": "local_evidence_failed",
                                   "type": type(e).__name__})
                    record["reason"] = "local_evidence_failed"
                    continue
                if config.stability_check:
                    try:
                        perturbed = solve(config.epsilon*10, "perturbed")
                        delta = np.abs(candidate-perturbed)
                        stability_delta[sl][own_unknown] = delta[own_unknown]
                        stability_compared[sl][own_unknown] = True
                        risk[sl] = np.maximum(risk[sl], np.where(
                            own_unknown, np.clip(delta/config.stability_threshold*.6, 0, 1), 0))
                        record["stability_disagreement_max"] = float(delta[own_unknown].max())
                    except (ValueError, RuntimeError, np.linalg.LinAlgError, MemoryError) as e:
                        errors.append({"box": list(box), "reason": "stability_solve_failed",
                                       "type": type(e).__name__, "detail_code": _safe_error_detail(e)})
                        record["reason"] = "stability_solve_failed"
                        record["detail_code"] = _safe_error_detail(e)
                        continue
                # Sparse solving exposes its unconstrained solution instead of
                # hiding out-of-range alpha behind clipping. Without a raw-alpha
                # location map, conservatively flag the complete unknown region.
                suspicious_clip = any(
                    d.get("unconstrained_alpha_min", 0) < -.01 or
                    d.get("unconstrained_alpha_max", 1) > 1.01
                    for d in record["solver_diagnostics"].values())
                if suspicious_clip:
                    raw_clipping_regions += 1
                    record["unconstrained_alpha_clipping_requires_review"] = True
                    risk[sl][own_unknown] = np.maximum(risk[sl][own_unknown], .6)
                alpha[sl][own_unknown] = candidate[own_unknown]
                resolved[sl][own_unknown] = True
                record["status"] = "review"
                solved_regions += 1
    unresolved = unknown & ~resolved
    risk[unresolved] = 1
    unstable = stability_compared & (stability_delta > config.stability_threshold)
    if unresolved.any() or errors:
        reasons.append("incomplete_or_failed_complete_component_solve")
        reasons.append("tiled_candidate_is_not_a_completed_hq_result")
    if low.any():
        reasons.append("low_local_fg_bg_contrast")
    if distant.any():
        reasons.append("insufficient_nearby_fg_bg_evidence")
    if unstable.any():
        reasons.append("regularization_perturbation_instability")
    if raw_clipping_regions:
        reasons.append("unconstrained_alpha_out_of_range_before_clipping")
    if unknown.any() and not config.stability_check:
        reasons.append("stability_check_disabled")
    comparison = stability_delta[stability_compared]
    report = {
        "schema": "echo.mask-edges.v2", "engine": "component_complete_cf_hq",
        "status": "review", "accepted": False,
        "quality_status": "blocked" if unresolved.any() or errors else "review",
        "semantic_alignment": "unverified", "config": asdict(config),
        "solver": ("injected_test_solver" if _solver is not None else
                   "batch_color.mask_edges_sparse.estimate_alpha_sparse_cf" if config.solver_backend == "sparse_cf" else
                   "pymatting.estimate_alpha_cf"),
        "solver_backend": config.solver_backend,
        "solver_space": config.solver_space,
        "solver_space_selection": "explicit_configuration_not_inferred",
        "pymatting_version": (_package_version("pymatting") if _solver is None and solver_calls and
                             (config.solver_backend == "cf" or config.sparse_preconditioner == "ichol") else None),
        "numba_version": _package_version("numba") if config.solver_backend == "sparse_cf" else None,
        "scipy_version": _package_version("scipy"), "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "geometry": {"width": t.shape[1], "height": t.shape[0]}, "resized": False,
        "unknown_pixels": int(unknown.sum()), "unresolved_pixels": int(unresolved.sum()),
        "known_pixels_changed": int(np.count_nonzero(alpha[~unknown] != t[~unknown])),
        "connected_components": int(component_count), "solved_regions": solved_regions,
        "solved_tiles": 0, "solver_calls": solver_calls, "solve_pixels": int(cost),
        "solve_unknown_pixels": int(unknown_cost),
        "active_budget_domain": "roi_pixels" if config.solver_backend == "cf" else "unknown_variables_and_additional_memory",
        "inactive_config_limits": (["max_unknown_pixels", "max_solve_unknown_pixels"] if config.solver_backend == "cf" else
                                   ["max_patch_pixels", "max_solve_pixels"]),
        "estimated_working_memory_bytes": peak_estimate,
        "memory_estimate_is_measured_peak": False,
        "memory_estimate_scope": "module_buffers_and_serial_CF_ROI_estimate_not_process_OS_limit",
        "overlap_disagreement_max": None, "overlap_disagreement_available": False,
        "stability_check": {"enabled": config.stability_check,
                            "method": "CF_epsilon_times_10_no_averaging",
                            "epsilon_primary": config.epsilon, "epsilon_perturbed": config.epsilon*10,
                            "compared_unknown_pixels": int(stability_compared.sum()),
                            "is_ground_truth_accuracy": False},
        "stability_disagreement_max": float(comparison.max()) if comparison.size else None,
        "stability_disagreement_p95": float(np.quantile(comparison, .95)) if comparison.size else None,
        "unstable_unknown_pixels": int(unstable.sum()),
        "unconstrained_clipping_review_regions": raw_clipping_regions,
        "unconstrained_alpha_diagnostics_available": any(
            "unconstrained_alpha_min" in d for p in plan_records for d in p["solver_diagnostics"].values()),
        "low_contrast_unknown_pixels": int(low.sum()),
        "insufficient_local_seed_pixels": int(distant.sum()),
        "review_reasons": reasons, "patch_errors": errors, "patch_warnings": warnings,
        "regions": plan_records, "elapsed_seconds": round(time.monotonic()-started, 3),
    }
    return alpha, risk, report

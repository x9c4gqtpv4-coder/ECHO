"""Global closed-form matting restricted to unknown variables, not independent tiles.

Independent implementation of the local-window Laplacian in Levin, Lischinski
and Weiss, *A Closed-Form Solution to Natural Image Matting* (CVPR 2006 / TPAMI
2008), https://doi.org/10.1109/TPAMI.2007.1177 .  PyMatting's MIT implementation
https://github.com/pymatting/pymatting is used as an optional numerical oracle
in tests; no upstream implementation is copied here.

Only complete 3x3 windows touching an unknown row contribute.  Known variables
are eliminated analytically: A=L_UU, b=-L_UK alpha_K. Assembly can be chunked,
but there is ONE global linear system, including couplings across chunk/known
pixel boundaries. Convergence is numerical evidence, never semantic approval.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import inspect
from pathlib import Path
import time

import numpy as np


class SparseCFError(RuntimeError):
    """Stable, safe machine-readable failures without upstream paths/messages."""
    _MESSAGES = {
        "bounded_preconditioner_capacity_exceeded": "Bounded preconditioner capacity exceeded",
        "preconditioner_factorization_failed": "Bounded preconditioner factorization failed",
        "iterative_solver_did_not_converge": "Sparse CF did not converge",
    }

    def __init__(self, detail_code):
        if detail_code not in self._MESSAGES:
            raise ValueError("Unsupported sparse CF detail code")
        self.detail_code = detail_code
        super().__init__(self._MESSAGES[detail_code])


@dataclass(frozen=True)
class SparseCFBudget:
    max_image_pixels: int = 25_000_000
    max_unknown_pixels: int = 1_000_000
    max_estimated_memory_mb: int = 1024
    assembly_batch_rows: int = 4096
    preconditioner: str = "jacobi"

    def validate(self):
        for name, low, high in (("max_image_pixels", 9, 40_000_000),
                                ("max_unknown_pixels", 1, 2_000_000),
                                ("max_estimated_memory_mb", 1, 4096),
                                ("assembly_batch_rows", 1, 65_536)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        if self.preconditioner not in ("jacobi", "ichol"):
            raise ValueError("preconditioner must be 'jacobi' or bounded 'ichol'")


@dataclass
class UnknownCFSystem:
    matrix: object
    rhs: np.ndarray
    unknown_flat: np.ndarray
    shape: tuple[int, int]
    report: dict


def _trimap_array(trimap):
    t = np.asarray(trimap)
    if t.ndim != 2 or min(t.shape) < 3 or t.dtype.kind not in "fiu":
        raise ValueError("Trimap must be a numeric [H,W] array with H,W >=3")
    if not np.isfinite(t).all() or np.any(t < 0) or np.any(t > 1):
        raise ValueError("Trimap must be finite and normalized to [0,1]")
    return t


def estimate_sparse_resources(trimap, *, budget=SparseCFBudget()):
    """Conservative additional solver memory, excluding caller RGB/trimap/HQ buffers.

    It is admission accounting, NOT a measured process peak or an OS limit.
    No full-ROI 25*N sparse array or float64 RGB copy is allocated.
    """
    budget.validate()
    raw = np.asarray(trimap)
    if raw.ndim != 2 or raw.size > budget.max_image_pixels:
        raise ValueError("Sparse CF image-pixel budget/geometry exceeded")
    t = _trimap_array(raw)
    pixels = t.size
    if pixels > budget.max_image_pixels:
        raise ValueError("Sparse CF image-pixel budget exceeded")
    unknown = int(np.count_nonzero((t != 0) & (t != 1)))
    if unknown > budget.max_unknown_pixels:
        raise ValueError("Sparse CF unknown-variable budget exceeded")
    # 12N covers output alpha or index image + logical validation buffers:
    # RGB finite/range validation uses at most 3N booleans before output exists;
    # output construction uses 8N float64 + N boolean. Known-point checking is
    # chunked (below), never two full-image floating-point gather copies.
    # 1024U covers
    # capacity-25 CSR, compaction, vectors, indices and conservative allocator
    # slack, including temporary int64 CSR indices used by optional ichol.
    # Factor storage is ADDITIONAL and explicitly capped; never inherit the
    # upstream ichol default of 250 million nonzeros (~4 GB).
    factor_capacity = min(128*unknown, 16_000_000) if budget.preconditioner == "ichol" else 0
    additional = pixels*12 + unknown*1024 + 32*1024*1024
    additional += 16*factor_capacity
    if additional > budget.max_estimated_memory_mb*1024*1024:
        raise ValueError("Sparse CF additional-memory estimate exceeds budget")
    return {"image_pixels": int(pixels), "unknown_pixels": unknown,
            "estimated_nnz_capacity": 25*unknown,
            "additional_working_bytes": int(additional),
            "estimated_working_bytes": int(additional),
            "memory_scope": "additional_solver_buffers_excluding_caller_rgb_trimap_and_hq_buffers",
            "memory_estimate_is_measured_peak": False,
            "preconditioner": budget.preconditioner,
            "factor_nnz_capacity": factor_capacity,
            "factor_capacity_bytes": 16*factor_capacity,
            "budget": asdict(budget)}


def _compiled_assembler():
    try:
        from numba import njit
    except ImportError as e:
        raise RuntimeError("Sparse CF requires the explicitly installed matting extra; no runtime downloads") from e

    @njit(cache=True)  # serial, no prange or worker pool
    def assemble_rows(rgb, t, unknown_flat, index, values, columns, rhs, windows,
                      start, stop, epsilon):
        h, w = t.shape
        for row in range(start, stop):
            p = unknown_flat[row]
            iy, ix = p//w, p % w
            coefficients = np.zeros(25, np.float64)
            # The same local window may be visited for several unknown rows;
            # this trades bounded extra computation for no full-image 3x3
            # covariance/inverse cache. Per-window arithmetic is float64 even
            # when the caller keeps the original RGB in float32.
            for cy in range(max(1, iy-1), min(h-2, iy+1)+1):
                for cx in range(max(1, ix-1), min(w-2, ix+1)+1):
                    mean = np.zeros(3, np.float64)
                    for wy in range(cy-1, cy+2):
                        for wx in range(cx-1, cx+2):
                            for ch in range(3):
                                mean[ch] += rgb[wy, wx, ch]/9.0
                    cov = np.zeros((3, 3), np.float64)
                    for wy in range(cy-1, cy+2):
                        for wx in range(cx-1, cx+2):
                            for a in range(3):
                                for b in range(3):
                                    cov[a, b] += ((rgb[wy, wx, a]-mean[a]) *
                                                  (rgb[wy, wx, b]-mean[b]))/9.0
                    for ch in range(3):
                        cov[ch, ch] += epsilon/9.0
                    inv = np.linalg.inv(cov)
                    left = np.zeros(3, np.float64)
                    for a in range(3):
                        for b in range(3):
                            left[a] += (rgb[iy, ix, b]-mean[b])*inv[b, a]
                    for jy in range(cy-1, cy+2):
                        for jx in range(cx-1, cx+2):
                            product = 0.0
                            for ch in range(3):
                                product += left[ch]*(rgb[jy, jx, ch]-mean[ch])
                            coefficient = -(1.0+product)/9.0
                            if iy == jy and ix == jx:
                                coefficient += 1.0
                            coefficients[(jy-iy+2)*5+jx-ix+2] += coefficient
                    # Count each active complete window once at its earliest
                    # unknown variable, rather than reporting repeated visits.
                    first = row
                    for wy in range(cy-1, cy+2):
                        for wx in range(cx-1, cx+2):
                            other = index[wy*w+wx]
                            if other >= 0 and other < first:
                                first = other
                    if first == row:
                        windows[row] += 1
            for slot in range(25):
                jy, jx = iy + slot//5-2, ix + slot % 5-2
                offset = row*25+slot
                # Explicit zero entries are removed after global assembly.
                values[offset], columns[offset] = 0.0, row
                if 0 <= jy < h and 0 <= jx < w:
                    target = index[jy*w+jx]
                    if target >= 0:
                        values[offset], columns[offset] = coefficients[slot], target
                    elif t[jy, jx] == 1:
                        rhs[row] -= coefficients[slot]
    return assemble_rows


_ASSEMBLER = None


def _count_known_changes(alpha, trimap, *, chunk_rows=64):
    """Bounded boolean comparison; avoid alpha[known] and trimap[known] copies."""
    changes = 0
    for start in range(0, trimap.shape[0], chunk_rows):
        t = trimap[start:start+chunk_rows]
        a = alpha[start:start+chunk_rows]
        changes += int(np.count_nonzero((t == 0) & (a != 0)))
        changes += int(np.count_nonzero((t == 1) & (a != 1)))
    return changes


def assemble_unknown_cf(image, trimap, *, epsilon=1e-7, budget=SparseCFBudget(),
                        reverse_batches=False):
    """Build exact radius-1 CF unknown system with bounded, serial row assembly."""
    global _ASSEMBLER
    if isinstance(epsilon, (bool, np.bool_)) or not np.isscalar(epsilon):
        raise ValueError("epsilon must be a positive finite number")
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or not 1e-12 <= epsilon <= 1e-3:
        raise ValueError("epsilon must be finite in 1e-12..1e-3")
    report = estimate_sparse_resources(trimap, budget=budget)
    t = np.asarray(trimap)
    rgb = np.asarray(image)
    if rgb.shape != (*t.shape, 3) or rgb.dtype.kind != "f":
        raise ValueError("RGB must be normalized floating point and match trimap geometry")
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or np.any(rgb > 1):
        raise ValueError("RGB must be finite and normalized to [0,1]")
    if rgb.dtype not in (np.float32, np.float64):
        raise ValueError("Sparse CF RGB must be float32 or float64")
    if not np.any(t == 0) or not np.any(t == 1):
        raise ValueError("Sparse CF needs known foreground AND known background")
    if type(reverse_batches) is not bool:
        raise ValueError("reverse_batches must be boolean")
    try:
        from scipy.sparse import csr_matrix
    except ImportError as e:
        raise RuntimeError("Sparse CF requires the explicitly installed matting extra; no runtime downloads") from e
    unknown_flat = np.flatnonzero((t != 0) & (t != 1))
    count = len(unknown_flat)
    index = np.full(t.size, -1, np.int32)
    index[unknown_flat] = np.arange(count, dtype=np.int32)
    values = np.empty(25*count, np.float64)
    columns = np.empty(25*count, np.int32)
    rhs = np.zeros(count, np.float64)
    windows = np.zeros(count, np.int32)
    started = time.monotonic()
    if count:
        if _ASSEMBLER is None:
            _ASSEMBLER = _compiled_assembler()
        starts = list(range(0, count, budget.assembly_batch_rows))
        if reverse_batches:
            starts.reverse()
        for start in starts:
            _ASSEMBLER(rgb, t, unknown_flat, index, values, columns, rhs, windows,
                       start, min(count, start+budget.assembly_batch_rows), epsilon)
    indptr = np.arange(count+1, dtype=np.int32)*25
    matrix = csr_matrix((values, columns, indptr), shape=(count, count))
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all() or not np.isfinite(rhs).all():
        raise RuntimeError("Sparse CF produced nonfinite system coefficients")
    if count and np.any(matrix.diagonal() <= 0):
        raise RuntimeError("Sparse CF system has unanchored/invalid diagonal")
    report.update({"engine": "unknown_domain_global_cf", "radius": 1, "epsilon": epsilon,
                   "nnz": int(matrix.nnz), "window_count": int(windows.sum()),
                   "assembly_seconds": time.monotonic()-started,
                   "assembly_reverse_batches": reverse_batches,
                   "global_system_count": 1 if count else 0,
                   "row_chunking_is_independent_alpha_solving": False,
                   "input_rgb_precision": str(rgb.dtype), "coefficient_precision": "float64"})
    return UnknownCFSystem(matrix, rhs, unknown_flat, t.shape, report)


def estimate_alpha_sparse_cf(image, trimap, laplacian_kwargs=None, cg_kwargs=None,
                             *, budget=SparseCFBudget(), return_report=False):
    """PyMatting-compatible call shape, with explicit resource/residual guards.

    Input color space is chosen by the caller, not guessed or converted here.
    Failure raises ValueError/RuntimeError; the HQ wrapper must mark it blocked.
    Clipping occurs only AFTER checking the unconstrained linear-system residual.
    """
    laplacian_kwargs = dict(laplacian_kwargs or {})
    cg_kwargs = dict(cg_kwargs or {})
    if set(laplacian_kwargs) - {"epsilon", "radius"}:
        raise ValueError("Unsupported sparse CF Laplacian option")
    radius = laplacian_kwargs.get("radius", 1)
    if isinstance(radius, (bool, np.bool_)) or radius != 1:
        raise ValueError("Sparse CF currently supports exact radius=1 only")
    if set(cg_kwargs) - {"maxiter", "rtol", "atol"}:
        raise ValueError("Unsupported sparse CF CG option")
    maxiter = cg_kwargs.get("maxiter", 1200)
    rtol, atol = cg_kwargs.get("rtol", 1e-7), cg_kwargs.get("atol", 1e-10)
    if type(maxiter) is not int or not 1 <= maxiter <= 10_000:
        raise ValueError("maxiter must be an integer in 1..10000")
    for key, val, lo, hi in (("rtol", rtol, 1e-12, 1e-3), ("atol", atol, 0, 1e-3)):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (float, int)) or not np.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"{key} is outside its explicit numerical bounds")
    started = time.monotonic()
    system = assemble_unknown_cf(image, trimap, epsilon=laplacian_kwargs.get("epsilon", 1e-7), budget=budget)
    try:
        from scipy.sparse.linalg import LinearOperator, cg
    except ImportError as e:
        raise RuntimeError("Sparse CF requires the explicitly installed matting extra") from e
    t = np.asarray(trimap)
    # Avoid nested where creating two full-size float64 result arrays.
    result = np.full(t.shape, .5, np.float64)
    result[t == 0], result[t == 1] = 0.0, 1.0
    iterations = 0
    residual_norm = residual_relative = raw_min = raw_max = 0.0
    clipped = 0
    preconditioner_seconds = 0.0
    factor_actual_nnz = 0
    preconditioner_identity = {"implementation": "inverse_diagonal_jacobi"}
    if len(system.unknown_flat):
        diagonal = system.matrix.diagonal()
        preconditioner_started = time.monotonic()
        if budget.preconditioner == "ichol":
            try:
                from pymatting.preconditioner.ichol import ichol
            except ImportError as e:
                raise RuntimeError("Bounded ichol requires the explicitly installed matting extra") from e
            # These shifts regularize the PRECONDITIONER, never the actual
            # equation. The final residual is measured against unchanged A,b.
            try:
                factor = ichol(system.matrix, max_nnz=system.report["factor_nnz_capacity"],
                               discard_threshold=1e-4, shifts=[0.0, 1e-4, 1e-3, 1e-2])
            except ValueError as error:
                # Inspect only to classify this known bounded backend failure;
                # never copy an arbitrary upstream message/path into artifacts.
                detail = ("bounded_preconditioner_capacity_exceeded"
                          if "max_nnz" in str(error)
                          else "preconditioner_factorization_failed")
                raise SparseCFError(detail) from None
            factor_actual_nnz = int(len(factor.Ltuple[0]))
            if factor_actual_nnz > system.report["factor_nnz_capacity"]:
                raise SparseCFError("bounded_preconditioner_capacity_exceeded")
            try:
                pymatting_version = version("pymatting")
            except PackageNotFoundError:
                pymatting_version = None
            preconditioner_identity = {
                "implementation": "pymatting.preconditioner.ichol.ichol",
                "pymatting_version": pymatting_version,
                "source_sha256": hashlib.sha256(Path(inspect.getfile(ichol)).read_bytes()).hexdigest(),
                "discard_threshold": 1e-4,
                "allowed_diagonal_shifts": [0.0, 1e-4, 1e-3, 1e-2],
                "actual_shift": None,
                "actual_shift_not_exposed_by_upstream": True,
                "shifts_modify_preconditioner_not_equation": True,
            }
            preconditioner = LinearOperator(system.matrix.shape, matvec=factor, dtype=np.float64)
        else:
            inverse = 1.0/diagonal
            preconditioner = LinearOperator(system.matrix.shape, matvec=lambda v: inverse*v, dtype=np.float64)
        preconditioner_seconds = time.monotonic()-preconditioner_started
        def iteration(_):
            nonlocal iterations
            iterations += 1
        solution, info = cg(system.matrix, system.rhs, x0=np.full(len(diagonal), .5),
                            M=preconditioner, maxiter=maxiter, rtol=rtol, atol=atol,
                            callback=iteration)
        if not np.isfinite(solution).all():
            raise RuntimeError("Sparse CF returned nonfinite alpha")
        residual_norm = float(np.linalg.norm(system.matrix@solution-system.rhs))
        rhs_norm = float(np.linalg.norm(system.rhs))
        residual_relative = residual_norm/max(rhs_norm, np.finfo(float).tiny)
        threshold = max(float(atol), float(rtol)*rhs_norm)
        # Independently recomputed residual, rather than trusting solver status
        # or a residual measured after clipping away numerical failures.
        if info != 0 or residual_norm > threshold*1.1 + 1e-12:
            raise SparseCFError("iterative_solver_did_not_converge")
        raw_min, raw_max = float(solution.min()), float(solution.max())
        clipped = int(np.count_nonzero((solution < 0) | (solution > 1)))
        result.flat[system.unknown_flat] = np.clip(solution, 0, 1)
    report = {**system.report, "status": "review", "accepted": False,
              "semantic_alignment": "unverified", "solver": "scipy.cg_"+budget.preconditioner,
              "preconditioner_seconds": preconditioner_seconds,
              "preconditioner_identity": preconditioner_identity,
              "factor_actual_nnz": factor_actual_nnz,
              "iterations": iterations, "residual_norm_before_clip": residual_norm,
              "relative_residual_before_clip": residual_relative,
              "unconstrained_alpha_min": raw_min, "unconstrained_alpha_max": raw_max,
              "clipped_unknown_pixels": clipped, "resized": False,
              "known_pixels_changed": _count_known_changes(result, t),
              "elapsed_seconds": time.monotonic()-started,
              "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return (result, report) if return_report else result

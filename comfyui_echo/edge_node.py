"""Optional CPU alpha refinement before ECHOReferenceMatch (no model downloads)."""
from __future__ import annotations

import json
import numpy as np


class ECHORefineMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "foreground_proposal": ("MASK",),
            "band_pixels": ("INT", {"default": 8, "min": 1, "max": 64}),
        }, "optional": {
            "sure_foreground": ("MASK",), "sure_background": ("MASK",), "unknown": ("MASK",),
            "quality": (["balanced", "high"], {"default": "balanced"}),
            "solver_space": (["srgb", "linear"], {"default": "srgb"}),
            "solver_backend": (["cf", "sparse_cf"], {"default": "cf"}),
            "context_pixels": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": "0 = quality preset default"}),
            "max_context_pixels": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": "0 = quality preset default"}),
            "memory_mb": ("INT", {"default": 1024, "min": 64, "max": 4096}),
            "max_unknown_pixels": ("INT", {"default": 500000, "min": 1, "max": 2000000}),
        }}

    RETURN_TYPES = ("MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("foreground_alpha", "background_alpha", "risk_not_confidence", "review_report")
    FUNCTION = "refine"
    CATEGORY = "ECHO/Mask repair"
    DESCRIPTION = "CPU original-resolution trimap matting. High: complete unknown domains + stability/risk review. White=foreground. No model downloads."

    def refine(self, image, foreground_proposal, band_pixels=8, quality="balanced", solver_space="srgb",
               context_pixels=0, max_context_pixels=0, memory_mb=1024, solver_backend="cf",
               max_unknown_pixels=500000, **marks):
        from batch_color.mask_edges import EdgeConfig, checked_alpha, make_trimap, refine_alpha
        import torch

        settings = {}
        for key, value in (("context", context_pixels), ("max_context", max_context_pixels)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer; 0 selects the preset default")
            if value:
                settings[key] = value
        if quality == "high":
            from batch_color.mask_edges_hq import HQEdgeConfig, refine_alpha_hq
            if solver_backend == "sparse_cf":
                settings["max_unknown_pixels"] = max_unknown_pixels
                settings["max_solve_unknown_pixels"] = max_unknown_pixels*2
            elif max_unknown_pixels != 500000:
                raise ValueError("max_unknown_pixels requires sparse_cf")
            config = HQEdgeConfig(solver_space=solver_space, solver_backend=solver_backend,
                                  sparse_preconditioner="ichol" if solver_backend == "sparse_cf" else "jacobi",
                                  max_estimated_memory_mb=memory_mb, **settings)
            estimator = refine_alpha_hq
        elif quality == "balanced":
            if solver_space != "srgb":
                raise ValueError("linear solver_space requires high quality; no silently ignored color-space choice")
            if solver_backend != "cf":
                raise ValueError("sparse_cf solver_backend requires high quality")
            if memory_mb != 1024:
                raise ValueError("memory_mb is a high-quality admission budget, not a balanced-mode memory limit")
            if max_unknown_pixels != 500000:
                raise ValueError("max_unknown_pixels requires high+sparse_cf")
            config = EdgeConfig(band=band_pixels, **settings)
            estimator = refine_alpha
        else:
            raise ValueError("Unsupported mask refinement quality")
        config.validate()
        if set(marks)-{"sure_foreground", "sure_background", "unknown"}:
            raise ValueError("Unknown correction input")

        def array(t):
            return t.detach().cpu().numpy()

        images = array(image)
        proposals = array(foreground_proposal)
        if images.ndim != 4 or proposals.ndim != 3 or len(images) != len(proposals):
            raise ValueError("Exact per-image proposal batch required; no mask broadcasting across poses")
        if len(images) == 0:
            raise ValueError("An empty batch is not a refined mask")
        supplied = {k: array(v) for k, v in marks.items() if v is not None}
        if any(v.shape != proposals.shape for v in supplied.values()):
            raise ValueError("Correction batches must match proposal geometry exactly")
        alphas, risks, reports = [], [], []
        for i, rgb in enumerate(images):
            prior = checked_alpha(proposals[i], rgb.shape[:2])
            trimap = make_trimap(prior, band=band_pixels, **{k: v[i] for k, v in supplied.items()})
            alpha, risk, report = estimator(rgb, trimap, config)
            if report["quality_status"] == "blocked":
                reasons = [r.get("reason", "unknown") for r in report.get("patch_errors", [])]
                raise RuntimeError("Mask refinement blocked; no downstream color run. "
                                   f"Reasons: {reasons}. Review trimap/context and memory budget; do not just widen feathering.")
            alphas.append(alpha)
            risks.append(risk)
            reports.append(report)
        a = np.stack(alphas)
        return (torch.from_numpy(a), torch.from_numpy(1-a), torch.from_numpy(np.stack(risks)),
                json.dumps(reports, ensure_ascii=False, allow_nan=False))

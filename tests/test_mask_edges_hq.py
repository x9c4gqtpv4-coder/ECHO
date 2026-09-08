import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_color.color import linear_to_srgb
from batch_color.mask_edges import make_trimap
from batch_color.mask_edges_hq import (HQEdgeConfig, refine_alpha_hq,
                                      _bounded_cf_preconditioner, _estimate_working_bytes)


def scene(h=48, w=64):
    y, x = np.mgrid[:h, :w]
    truth = np.clip((min(h, w)*.32-np.hypot(x-w/2, y-h/2))/3, 0, 1).astype(np.float32)
    foreground, background = np.array([.8, .15, .1]), np.array([.1, .4, .8])
    rgb = truth[..., None]*foreground + (1-truth[..., None])*background
    trimap = make_trimap((truth > .5).astype(float), band=4)
    return rgb.astype(np.float32), trimap, truth


def known_preserving_solver(rgb, trimap, **kwargs):
    result = np.clip((rgb[..., 0]-.1)/.7, 0, 1).astype(np.float32)
    result[trimap != .5] = trimap[trimap != .5]
    return result


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Optional matting dependencies absent")
class HQEdgeTests(unittest.TestCase):
    def test_full_component_exact_constraints_and_no_tile_average(self):
        rgb, t, truth = scene()
        calls = []
        def solver(i, t, **kwargs):
            calls.append((i.shape, kwargs))
            return known_preserving_solver(i, t, **kwargs)
        alpha, _, report = refine_alpha_hq(rgb, t, _solver=solver)
        np.testing.assert_allclose(alpha, truth, atol=1e-6)
        np.testing.assert_array_equal(alpha[t != .5], t[t != .5])
        self.assertEqual(report["known_pixels_changed"], 0)
        self.assertEqual(report["unresolved_pixels"], 0)
        self.assertEqual(report["solved_regions"], 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertNotEqual(calls[0][1]["laplacian_kwargs"]["epsilon"],
                            calls[1][1]["laplacian_kwargs"]["epsilon"])
        self.assertIsNone(report["overlap_disagreement_max"])
        self.assertFalse(report["overlap_disagreement_available"])
        self.assertEqual(report["schema"], "echo.mask-edges.v2")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["semantic_alignment"], "unverified")

    def test_perturbation_is_risk_not_averaged_alpha(self):
        rgb, t, _ = scene()
        def solver(i, t, **kwargs):
            result = t.copy()
            result[t == .5] = .2 if kwargs["laplacian_kwargs"]["epsilon"] < 5e-7 else .7
            return result
        alpha, risk, report = refine_alpha_hq(rgb, t, _solver=solver)
        np.testing.assert_allclose(alpha[t == .5], .2)
        self.assertEqual(report["unstable_unknown_pixels"], int(np.count_nonzero(t == .5)))
        self.assertGreaterEqual(risk[t == .5].min(), .99)
        self.assertIn("regularization_perturbation_instability", report["review_reasons"])
        self.assertEqual(report["quality_status"], "review")

    def test_stability_failure_blocks_primary_and_keeps_unknown(self):
        rgb, t, _ = scene()
        def solver(i, t, **kwargs):
            if kwargs["laplacian_kwargs"]["epsilon"] > 5e-7:
                raise RuntimeError("perturbation did not converge")
            return known_preserving_solver(i, t, **kwargs)
        alpha, risk, report = refine_alpha_hq(rgb, t, _solver=solver)
        np.testing.assert_array_equal(alpha, t)
        self.assertTrue(np.all(risk[t == .5] == 1))
        self.assertEqual(report["quality_status"], "blocked")
        self.assertEqual(report["patch_errors"][0]["reason"], "stability_solve_failed")

    def test_adjacent_unknown_components_share_context_solve(self):
        t = np.zeros((48, 80), np.float32)
        t[8:40, 8:72] = 1
        t[16:20, 20:24] = .5
        t[16:20, 29:33] = .5
        rgb = np.repeat(t[..., None], 3, axis=2)
        _, _, report = refine_alpha_hq(rgb, t, _solver=lambda i, t, **kw: t)
        self.assertEqual(report["connected_components"], 2)
        self.assertEqual(report["solved_regions"], 1)
        self.assertEqual(report["regions"][0]["component_count"], 2)
        self.assertEqual(report["unresolved_pixels"], 0)

    def test_distant_components_solve_separately_with_no_overlap_of_unknown(self):
        t = np.zeros((48, 160), np.float32)
        t[10:38, 10:36] = 1
        t[10:38, 124:150] = 1
        t[18:24, 20:26] = .5
        t[18:24, 134:140] = .5
        rgb = np.repeat(t[..., None], 3, axis=2)
        _, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(context=8), _solver=lambda i, t, **kw: t)
        self.assertEqual(report["solved_regions"], 2)
        self.assertEqual(report["unresolved_pixels"], 0)
        self.assertEqual(report["solver_calls"], 4)

    def test_context_grows_until_foreground_and_background_present(self):
        t = np.ones((96, 112), np.float32)
        t[:, :10] = 0
        t[40:44, 30:34] = .5
        rgb = np.repeat(t[..., None], 3, axis=2)
        _, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(context=4, max_context=64),
                                      _solver=lambda i, t, **kw: t)
        self.assertGreater(report["regions"][0]["context"], 4)
        self.assertEqual(report["unresolved_pixels"], 0)

    def test_context_closure_absorbs_previously_planned_component(self):
        t = np.ones((80, 180), np.float32)
        t[:, :5], t[:, 175:] = 0, 0
        t[30:34, 10:14], t[30:34, 65:69] = .5, .5
        rgb = np.repeat(t[..., None], 3, axis=2)
        _, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(context=4, max_context=96),
                                      _solver=lambda i, t, **kw: t)
        self.assertEqual(report["solved_regions"], 1)
        self.assertEqual(report["regions"][0]["component_count"], 2)
        self.assertEqual(report["unresolved_pixels"], 0)

    def test_missing_local_seeds_blocks_instead_of_unbounded_context(self):
        t = np.ones((80, 180), np.float32)
        t[:, :4] = 0
        t[30:34, 150:154] = .5
        _, _, report = refine_alpha_hq(np.ones((80, 180, 3))*.5, t,
            HQEdgeConfig(context=4, max_context=8), _solver=lambda i, t, **kw: t)
        self.assertEqual(report["quality_status"], "blocked")
        self.assertEqual(report["solver_calls"], 0)
        self.assertEqual(report["patch_errors"][0]["reason"], "missing_fg_or_bg_context")

    def test_local_low_contrast_not_hidden_by_far_patch_medians(self):
        rgb, t, _ = scene(80, 96)
        # Create a genuinely ambiguous neighborhood on one edge while leaving
        # the majority of the patch strongly separated in foreground/background.
        rgb[30:48, 14:40] = .5
        _, risk, report = refine_alpha_hq(rgb, t, _solver=lambda i, t, **kw: t)
        self.assertGreater(report["low_contrast_unknown_pixels"], 0)
        self.assertIn("low_local_fg_bg_contrast", report["review_reasons"])
        self.assertGreater(risk[30:48, 14:40].max(), .5)

    def test_uniform_patch_never_has_zero_risk(self):
        rgb, t, _ = scene()
        _, risk, report = refine_alpha_hq(rgb*0+.5, t, _solver=lambda i, t, **kw: t)
        self.assertTrue(np.all(risk[t == .5] >= .6))
        self.assertEqual(report["low_contrast_unknown_pixels"], int((t == .5).sum()))
        self.assertFalse(report["accepted"])

    def test_remote_seeds_are_explicit_risk(self):
        t = np.full((48, 80), .5, np.float32)
        t[:, :4], t[:, -4:] = 0, 1
        rgb = np.repeat(np.linspace(0, 1, 80)[None, :, None], 48, axis=0)
        rgb = np.repeat(rgb, 3, axis=2)
        _, risk, report = refine_alpha_hq(rgb, t, HQEdgeConfig(local_seed_radius=10),
                                          _solver=lambda i, t, **kw: t)
        self.assertGreater(report["insufficient_local_seed_pixels"], 0)
        self.assertGreaterEqual(risk[:, 40].min(), .7)

    def test_budget_blocks_whole_component_without_hidden_tiling(self):
        rgb, t, _ = scene()
        for config in (HQEdgeConfig(max_patch_pixels=1), HQEdgeConfig(max_solve_pixels=1),
                       HQEdgeConfig(max_estimated_memory_mb=33)):
            alpha, risk, report = refine_alpha_hq(rgb, t, config, _solver=known_preserving_solver)
            np.testing.assert_array_equal(alpha, t)
            self.assertEqual(report["quality_status"], "blocked")
            self.assertEqual(report["solver_calls"], 0)
            self.assertEqual(report["solved_tiles"], 0)
            self.assertTrue(np.all(risk[t == .5] == 1))

    def test_budget_reserves_second_solve_before_primary(self):
        rgb, t, _ = scene()
        _, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(max_solve_pixels=rgb.shape[0]*rgb.shape[1]),
                                      _solver=known_preserving_solver)
        self.assertEqual(report["quality_status"], "blocked")
        self.assertEqual(report["solver_calls"], 0)

    def test_bad_solver_outputs_rejected_with_fixed_constraints_restored(self):
        rgb, t, _ = scene()
        solvers = (lambda i, t, **kw: t*0+np.nan, lambda i, t, **kw: t*0+2,
                   lambda i, t, **kw: t*0+.5, lambda i, t, **kw: np.zeros((3, 3)))
        for solver in solvers:
            alpha, _, report = refine_alpha_hq(rgb, t, _solver=solver)
            np.testing.assert_array_equal(alpha, t)
            self.assertEqual(report["quality_status"], "blocked")
            self.assertEqual(report["patch_errors"][0]["reason"], "solver_failed")

    def test_missing_known_class_blocks_even_without_unknown_band(self):
        rgb, t, _ = scene()
        for candidate in (t*0, t*0+1, t*0+.5, np.where(t == 0, .5, t), np.where(t == 1, .5, t)):
            _, _, report = refine_alpha_hq(rgb, candidate, _solver=known_preserving_solver)
            self.assertEqual(report["quality_status"], "blocked")
            self.assertEqual(report["solver_calls"], 0)
        hard = (t >= .5).astype(np.float32)
        alpha, _, report = refine_alpha_hq(rgb, hard, _solver=known_preserving_solver)
        np.testing.assert_array_equal(alpha, hard)
        self.assertEqual(report["quality_status"], "review")
        self.assertIn("no_unknown_band_no_boundary_estimation", report["review_reasons"])

    def test_base_memory_preflight_precedes_normalization_and_result_allocation(self):
        rgb, t, _ = scene()
        for trimap in (t, t*0, t*0+1):
            with patch("batch_color.mask_edges_hq.checked_rgb") as normalizer:
                with self.assertRaisesRegex(ValueError, "before result allocation"):
                    refine_alpha_hq(rgb, trimap, HQEdgeConfig(max_estimated_memory_mb=32))
                normalizer.assert_not_called()

    def test_geometry_finite_encoding_and_config_errors_rejected(self):
        rgb, t, _ = scene()
        for bad in (t.T, t*255, t+np.nan, np.zeros((*t.shape, 1))):
            with self.assertRaises(ValueError):
                refine_alpha_hq(rgb, bad)
        for config in (HQEdgeConfig(context=True), HQEdgeConfig(context=97, max_context=96),
                       HQEdgeConfig(solver_space="auto"), HQEdgeConfig(epsilon=np.nan),
                       HQEdgeConfig(stability_check=1), HQEdgeConfig(max_image_pixels=9),
                       HQEdgeConfig(solver_backend="auto"), HQEdgeConfig(sparse_preconditioner="unbounded")):
            with self.assertRaises(ValueError):
                refine_alpha_hq(rgb, t, config)

    def test_linear_mode_is_explicit_conversion_not_guess(self):
        rgb_linear, t, truth = scene()
        encoded = linear_to_srgb(rgb_linear)
        alpha, _, report = refine_alpha_hq(encoded, t, HQEdgeConfig(solver_space="linear"),
                                           _solver=known_preserving_solver)
        np.testing.assert_allclose(alpha, truth, atol=1e-6)
        self.assertEqual(report["solver_space"], "linear")
        self.assertEqual(report["solver_space_selection"], "explicit_configuration_not_inferred")

    def test_disabled_stability_is_disclosed_not_zero_disagreement(self):
        rgb, t, _ = scene()
        _, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(stability_check=False),
                                      _solver=known_preserving_solver)
        self.assertEqual(report["solver_calls"], 1)
        self.assertIsNone(report["stability_disagreement_max"])
        self.assertIn("stability_check_disabled", report["review_reasons"])

    def test_missing_optional_solver_dependency_is_explicit(self):
        rgb, t, _ = scene()
        with patch("batch_color.mask_edges_hq._solver_factory", side_effect=RuntimeError("not installed")):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                refine_alpha_hq(rgb, t)

    def test_sparse_backend_uses_unknown_budgets_and_retains_float32_inputs(self):
        rgb, t, truth = scene()
        observed = []
        def solver(i, t, **kwargs):
            observed.append((i.dtype, t.dtype, kwargs["budget"].max_unknown_pixels))
            return known_preserving_solver(i, t, **kwargs)
        # The legacy CF ROI limits are NOT silently reinterpreted as unknown
        # limits; the selected sparse mode declares them explicitly inactive.
        config = HQEdgeConfig(solver_backend="sparse_cf", max_patch_pixels=1, max_solve_pixels=1)
        alpha, _, report = refine_alpha_hq(rgb, t, config, _solver=solver)
        np.testing.assert_allclose(alpha, truth, atol=1e-6)
        self.assertEqual(report["solver_backend"], "sparse_cf")
        self.assertEqual(report["solver"], "injected_test_solver")
        self.assertEqual(report["solve_unknown_pixels"], 2*int((t == .5).sum()))
        self.assertEqual(report["inactive_config_limits"], ["max_patch_pixels", "max_solve_pixels"])
        self.assertTrue(all(i == np.float32 and t == np.float32 for i, t, _ in observed))
        self.assertFalse(report["unconstrained_alpha_diagnostics_available"])

    def test_sparse_unknown_budget_failure_happens_before_solving(self):
        rgb, t, _ = scene()
        for config in (HQEdgeConfig(solver_backend="sparse_cf", max_unknown_pixels=1),
                       HQEdgeConfig(solver_backend="sparse_cf", max_solve_unknown_pixels=1)):
            alpha, risk, report = refine_alpha_hq(rgb, t, config, _solver=known_preserving_solver)
            np.testing.assert_array_equal(alpha, t)
            self.assertEqual(report["quality_status"], "blocked")
            self.assertEqual(report["solver_calls"], 0)
            self.assertTrue(np.all(risk[t == .5] == 1))

    def test_sparse_second_solve_unknown_budget_reserved_up_front(self):
        rgb, t, _ = scene()
        config = HQEdgeConfig(solver_backend="sparse_cf", max_solve_unknown_pixels=int((t == .5).sum()))
        _, _, report = refine_alpha_hq(rgb, t, config, _solver=known_preserving_solver)
        self.assertEqual(report["solver_calls"], 0)
        self.assertEqual(report["quality_status"], "blocked")
        self.assertEqual(report["patch_errors"][0]["reason"], "cumulative_unknown_solve_pixel_budget_exceeded")

    def test_sparse_raw_alpha_diagnostics_not_lost_after_clipping(self):
        from batch_color.mask_edges_sparse import SparseCFBudget, estimate_sparse_resources
        rgb, t, _ = scene()
        def solver(i, t, **kwargs):
            result = t.copy()
            result[t == .5] = .2
            diagnostics = {"iterations": 12, "residual_norm_before_clip": 1e-9,
                "unconstrained_alpha_min": -.05, "unconstrained_alpha_max": 1.1,
                "clipped_unknown_pixels": 10, "implementation_sha256": "test-diagnostic"}
            return result, diagnostics
        with patch("batch_color.mask_edges_hq._sparse_tools",
                   return_value=(SparseCFBudget, solver, estimate_sparse_resources)):
            alpha, risk, report = refine_alpha_hq(rgb, t, HQEdgeConfig(solver_backend="sparse_cf"))
        self.assertTrue(report["unconstrained_alpha_diagnostics_available"])
        self.assertEqual(report["unconstrained_clipping_review_regions"], 1)
        self.assertIn("unconstrained_alpha_out_of_range_before_clipping", report["review_reasons"])
        self.assertTrue(np.all(risk[t == .5] >= .6))
        self.assertEqual(set(report["regions"][0]["solver_diagnostics"]), {"primary", "perturbed"})
        self.assertEqual(report["regions"][0]["solver_diagnostics"]["primary"]["clipped_unknown_pixels"], 10)
        np.testing.assert_array_equal(alpha[t != .5], t[t != .5])

    @unittest.skipUnless(importlib.util.find_spec("numba"), "Optional Numba absent")
    def test_real_sparse_backend_reports_both_passes_and_known_constraints(self):
        rgb, t, truth = scene(32, 40)
        alpha, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(
            solver_backend="sparse_cf", sparse_preconditioner="jacobi"))
        self.assertEqual(report["quality_status"], "review")
        self.assertEqual(report["unresolved_pixels"], 0)
        self.assertEqual(report["solver"], "batch_color.mask_edges_sparse.estimate_alpha_sparse_cf")
        self.assertIsNone(report["pymatting_version"])
        diagnostics = report["regions"][0]["solver_diagnostics"]
        self.assertEqual(set(diagnostics), {"primary", "perturbed"})
        self.assertEqual(diagnostics["primary"]["input_rgb_precision"], "float32")
        self.assertLess(diagnostics["primary"]["relative_residual_before_clip"], 2e-7)
        self.assertLess(float(np.mean(np.abs(alpha[t == .5]-truth[t == .5]))), .003)
        np.testing.assert_array_equal(alpha[t != .5], t[t != .5])

    @unittest.skipUnless(importlib.util.find_spec("pymatting") and importlib.util.find_spec("numba"),
                         "Optional matting dependencies absent")
    def test_sparse_bounded_ichol_is_accounted_and_reported(self):
        rgb, t, truth = scene(32, 40)
        alpha, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(
            solver_backend="sparse_cf", sparse_preconditioner="ichol"))
        self.assertEqual(report["quality_status"], "review")
        self.assertIsNotNone(report["pymatting_version"])
        diagnostics = report["regions"][0]["solver_diagnostics"]["primary"]
        self.assertEqual(diagnostics["preconditioner"], "ichol")
        self.assertEqual(diagnostics["solver"], "scipy.cg_ichol")
        self.assertEqual(diagnostics["factor_nnz_capacity"], 128*int((t == .5).sum()))
        self.assertLess(diagnostics["relative_residual_before_clip"], 2e-7)
        self.assertLess(float(np.mean(np.abs(alpha[t == .5]-truth[t == .5]))), .003)
        np.testing.assert_array_equal(alpha[t != .5], t[t != .5])

    def test_classic_cf_preconditioner_never_uses_upstream_4gb_capacity(self):
        calls, diagnostics = [], {}
        class Factor:
            Ltuple = (np.zeros(4),)
        def fake_ichol(matrix, **kwargs):
            calls.append(kwargs)
            return Factor()
        preconditioner = _bounded_cf_preconditioner(100, diagnostics, _ichol=fake_ichol)
        preconditioner(object())
        self.assertEqual(calls[0]["max_nnz"], 12_800)
        self.assertNotEqual(calls[0]["max_nnz"], 250_000_000)
        self.assertEqual(calls[0]["discard_threshold"], 1e-4)
        self.assertEqual(calls[0]["shifts"], [0.0, 1e-4, 1e-3, 1e-2, .1, .5, 1.0,
                                           10.0, 100.0, 1000.0, 10000.0, 100000.0])
        self.assertEqual(diagnostics["factor_actual_nnz"], 4)
        self.assertFalse(diagnostics["unconstrained_alpha_diagnostics_available"])

    def test_classic_cf_factor_capacity_is_admitted_before_solving(self):
        rgb, t, _ = scene()
        _, _, report = refine_alpha_hq(rgb, t, _solver=known_preserving_solver)
        region = report["regions"][0]
        capacity = min(128*int((t == .5).sum()), 16_000_000)
        self.assertEqual(region["cf_factor_nnz_capacity"], capacity)
        self.assertEqual(region["estimated_working_bytes"],
                         _estimate_working_bytes(t.size, region["patch_pixels"])+16*capacity)
        self.assertFalse(report["unconstrained_alpha_diagnostics_available"])

    def test_classic_cf_capacity_failure_blocks_without_larger_retry(self):
        rgb, t, _ = scene()
        def solver(i, t, **kwargs):
            raise ValueError("bounded ichol capacity exhausted")
        alpha, _, report = refine_alpha_hq(rgb, t, _solver=solver)
        np.testing.assert_array_equal(alpha, t)
        self.assertEqual(report["quality_status"], "blocked")
        self.assertEqual(report["solver_calls"], 1)

    def test_classic_cf_factor_failures_have_safe_codes_without_upstream_text(self):
        for upstream_text, expected in (
                ("max_nnz exhausted at /private/account-token", "bounded_preconditioner_capacity_exceeded"),
                ("factor failed at /private/account-token", "preconditioner_factorization_failed")):
            def fail(matrix, **kwargs):
                raise ValueError(upstream_text)
            preconditioner = _bounded_cf_preconditioner(100, {}, _ichol=fail)
            with self.assertRaises(RuntimeError) as caught:
                preconditioner(object())
            self.assertEqual(caught.exception.detail_code, expected)
            self.assertNotIn("/private/account-token", str(caught.exception))
            self.assertTrue(caught.exception.__suppress_context__)

    def test_primary_and_stability_failures_preserve_only_allowed_detail_codes(self):
        rgb, t, _ = scene()
        class CodedError(RuntimeError):
            def __init__(self, code):
                self.detail_code = code
                super().__init__("sensitive upstream text at /private/account-token")
        for pass_name in ("primary", "perturbed"):
            for code in ("bounded_preconditioner_capacity_exceeded", "preconditioner_factorization_failed",
                         "iterative_solver_did_not_converge", "iterative_private_secret", "/private/account-token",
                         {"secret": "value"}, None):
                def fail(i, trimap, **kwargs):
                    if pass_name == "perturbed" and kwargs["laplacian_kwargs"]["epsilon"] < 5e-7:
                        return known_preserving_solver(i, trimap, **kwargs)
                    raise CodedError(code)
                alpha, _, report = refine_alpha_hq(rgb, t, _solver=fail)
                error = report["patch_errors"][0]
                expected = code if isinstance(code, str) and code in (
                    "bounded_preconditioner_capacity_exceeded", "preconditioner_factorization_failed",
                    "iterative_solver_did_not_converge") else None
                self.assertEqual(error["detail_code"], expected)
                self.assertEqual(report["regions"][0]["detail_code"], expected)
                self.assertEqual(error["reason"], "solver_failed" if pass_name == "primary" else "stability_solve_failed")
                self.assertEqual(report["quality_status"], "blocked")
                self.assertNotIn("/private/account-token", json.dumps(report))
                np.testing.assert_array_equal(alpha, t)

    @unittest.skipUnless(importlib.util.find_spec("pymatting"), "Optional PyMatting absent")
    def test_real_cf_recovers_small_controlled_gradient(self):
        rgb, t, truth = scene(32, 40)
        alpha, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(maxiter=600))
        self.assertEqual(report["quality_status"], "review")
        self.assertEqual(report["unresolved_pixels"], 0)
        self.assertLess(float(np.mean(np.abs(alpha[t == .5]-truth[t == .5]))), .003)
        np.testing.assert_array_equal(alpha[t != .5], t[t != .5])

    @unittest.skipUnless(importlib.util.find_spec("pymatting"), "Optional PyMatting absent")
    def test_component_domains_match_uncut_global_cf_on_separate_objects(self):
        from pymatting import estimate_alpha_cf
        y, x = np.mgrid[:48, :160]
        truth = np.maximum(np.clip((12-np.hypot(x-25, y-24))/3, 0, 1),
                           np.clip((12-np.hypot(x-133, y-24))/3, 0, 1)).astype(np.float32)
        rgb = truth[..., None]*np.array([.8, .15, .1]) + (1-truth[..., None])*np.array([.1, .4, .8])
        rgb = rgb.astype(np.float32)
        t = make_trimap((truth > .5).astype(float), band=3)
        alpha, _, report = refine_alpha_hq(rgb, t, HQEdgeConfig(context=3, stability_check=False))
        global_alpha = estimate_alpha_cf(rgb.astype(np.float64), t.astype(np.float64),
            laplacian_kwargs={"epsilon": 1e-7, "radius": 1}, cg_kwargs={"maxiter": 1200, "rtol": 1e-7})
        self.assertEqual(report["solved_regions"], 2)
        np.testing.assert_allclose(alpha, global_alpha, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

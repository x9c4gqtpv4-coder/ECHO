"""Small full-system equivalence tests, not production segmentation accuracy."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from batch_color.mask_edges_sparse import (SparseCFBudget, assemble_unknown_cf,
    estimate_alpha_sparse_cf, estimate_sparse_resources, _count_known_changes, SparseCFError)


OPTIONAL = all(importlib.util.find_spec(name) for name in ("pymatting", "scipy", "numba"))


def fixture(kind="holes"):
    y, x = np.mgrid[:17, :23]
    image = np.stack([.1+x*.02, .15+y*.02, .2+(x+y)*.008], -1)
    t = np.zeros((17, 23), np.float64)
    t[3:14, 4:19] = 1
    t[2:15, 3:20][t[2:15, 3:20] == 0] = .5
    if kind == "holes":
        t[6:11, 8:15] = .5
        t[8:9, 10:13] = 0
    elif kind == "one_known_gap":
        t[:] = 0
        t[:, 8], t[:, 10], t[:, 11:] = .5, .5, 1
    elif kind == "frame":
        t[:, :5] = .5
        t[3:14, 5:10] = 1
    return image.astype(np.float64), t


@unittest.skipUnless(OPTIONAL, "optional matting dependencies not installed")
class SparseCFTests(unittest.TestCase):
    def test_unknown_matrix_and_rhs_match_full_cf_with_holes_frame_and_known_gap(self):
        from pymatting.laplacian.cf_laplacian import cf_laplacian
        for kind in ("holes", "frame", "one_known_gap"):
            with self.subTest(kind=kind):
                image, trimap = fixture(kind)
                system = assemble_unknown_cf(image, trimap)
                u = (trimap == .5).ravel()
                full = cf_laplacian(image, epsilon=1e-7, radius=1)
                expected = full[u, :][:, u]
                rhs = -(full[u, :][:, ~u] @ (trimap.ravel()[~u] == 1))
                np.testing.assert_allclose(system.matrix.toarray(), expected.toarray(), atol=2e-8, rtol=2e-8)
                np.testing.assert_allclose(system.rhs, rhs, atol=2e-8, rtol=2e-8)
                np.testing.assert_allclose(system.matrix.toarray(), system.matrix.toarray().T, atol=1e-10)
                self.assertLessEqual(system.matrix.nnz, 25*int(u.sum()))

    def test_unknowns_couple_across_one_known_pixel(self):
        image, trimap = fixture("one_known_gap")
        system = assemble_unknown_cf(image, trimap)
        ids = {flat: i for i, flat in enumerate(system.unknown_flat)}
        left, right = ids[8*23+8], ids[8*23+10]
        self.assertGreater(abs(system.matrix[left, right]), 1e-8)

    def test_batch_order_and_size_do_not_change_global_system(self):
        image, trimap = fixture()
        reference = assemble_unknown_cf(image, trimap)
        other = assemble_unknown_cf(image, trimap, budget=SparseCFBudget(assembly_batch_rows=7), reverse_batches=True)
        np.testing.assert_array_equal(other.matrix.toarray(), reference.matrix.toarray())
        np.testing.assert_array_equal(other.rhs, reference.rhs)
        self.assertEqual(other.report["window_count"], reference.report["window_count"])

    def test_alpha_matches_upstream_and_preserves_known_pixels(self):
        from pymatting import estimate_alpha_cf
        y, x = np.mgrid[:35, :49]
        alpha = np.clip((x-y*.2-13)/8, 0, 1)
        image = alpha[..., None]*[.8, .15, .1] + (1-alpha[..., None])*[.1, .4, .8]
        trimap = np.where(alpha == 0, 0, np.where(alpha == 1, 1, .5))
        # eps=1e-6 avoids the hand-expanded inverse's cancellation on exactly
        # rank-one RGB covariance in the upstream numerical oracle. The default
        # epsilon is separately checked against analytic truth/dense LAPACK.
        expected = estimate_alpha_cf(image.astype(np.float64), trimap,
                                     laplacian_kwargs={"epsilon": 1e-6},
                                     cg_kwargs={"maxiter": 2000, "rtol": 1e-9})
        actual, report = estimate_alpha_sparse_cf(image, trimap,
                              laplacian_kwargs={"epsilon": 1e-6},
                              cg_kwargs={"maxiter": 2000, "rtol": 1e-9}, return_report=True)
        np.testing.assert_allclose(actual, expected, atol=3e-6)
        np.testing.assert_array_equal(actual[trimap != .5], trimap[trimap != .5])
        self.assertLess(report["relative_residual_before_clip"], 1.1e-9)
        self.assertFalse(report["accepted"])

    def test_default_epsilon_matrix_matches_independent_dense_window_formula(self):
        from scipy.linalg import solve
        rng = np.random.default_rng(8)
        image = rng.uniform(.05, .95, (7, 9, 3))
        t = np.zeros((7, 9), np.float64)
        t[1:6, 2:7], t[2:5, 4:6] = .5, 1
        n = t.size
        dense = np.zeros((n, n))
        for cy in range(1, t.shape[0]-1):
            for cx in range(1, t.shape[1]-1):
                yy, xx = np.mgrid[cy-1:cy+2, cx-1:cx+2]
                indices = (yy*t.shape[1]+xx).ravel()
                colors = image[yy, xx].reshape(9, 3)
                centered = colors-colors.mean(axis=0)
                regularized = centered.T@centered + 1e-7*np.eye(3)
                local = np.eye(9)-np.ones((9, 9))/9-centered@solve(regularized, centered.T, assume_a="pos")
                dense[np.ix_(indices, indices)] += local
        system = assemble_unknown_cf(image, t)
        u = (t == .5).ravel()
        np.testing.assert_allclose(system.matrix.toarray(), dense[np.ix_(u, u)], atol=1e-11)
        np.testing.assert_allclose(system.rhs, -dense[np.ix_(u, ~u)]@t.ravel()[~u], atol=1e-11)

    def test_default_epsilon_collinear_scene_tracks_analytic_truth(self):
        y, x = np.mgrid[:35, :49]
        alpha = np.clip((x-y*.2-13)/8, 0, 1)
        image = alpha[..., None]*[.8, .15, .1]+(1-alpha[..., None])*[.1, .4, .8]
        t = np.where(alpha == 0, 0, np.where(alpha == 1, 1, .5))
        result = estimate_alpha_sparse_cf(image, t, cg_kwargs={"maxiter": 2000, "rtol": 1e-9})
        self.assertLess(float(np.mean(np.abs(result-alpha))), 1e-6)

    def test_no_unknown_preserves_hard_trimap(self):
        image, t = fixture()
        t[t == .5] = 0
        result, report = estimate_alpha_sparse_cf(image, t, return_report=True)
        np.testing.assert_array_equal(result, t)
        self.assertEqual(report["iterations"], 0)

    def test_float32_input_keeps_double_precision_coefficients(self):
        image, trimap = fixture()
        image, trimap = image.astype(np.float32), trimap.astype(np.float32)
        a = assemble_unknown_cf(image, trimap)
        b = assemble_unknown_cf(image.astype(np.float64), trimap.astype(np.float64))
        np.testing.assert_array_equal(a.matrix.toarray(), b.matrix.toarray())
        np.testing.assert_array_equal(a.rhs, b.rhs)
        self.assertEqual(a.report["input_rgb_precision"], "float32")

    def test_preflight_budget_rejects_before_assembly(self):
        image, trimap = fixture()
        for budget in (SparseCFBudget(max_unknown_pixels=1),
                       SparseCFBudget(max_estimated_memory_mb=1)):
            with patch("batch_color.mask_edges_sparse._compiled_assembler", side_effect=AssertionError("must not run")):
                with self.assertRaises(ValueError):
                    assemble_unknown_cf(image, trimap, budget=budget)

    def test_residual_failure_is_not_hidden_by_clipping(self):
        image, trimap = fixture()
        u = np.count_nonzero(trimap == .5)
        with patch("scipy.sparse.linalg.cg", return_value=(np.full(u, 9.0), 0)):
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                estimate_alpha_sparse_cf(image, trimap)

    def test_nonconvergence_is_explicit(self):
        image, trimap = fixture()
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            estimate_alpha_sparse_cf(image, trimap, cg_kwargs={"maxiter": 1, "rtol": 1e-10})

    def test_invalid_contracts_and_unsupported_radius_rejected(self):
        image, trimap = fixture()
        for kwargs in ({"laplacian_kwargs": {"radius": 2}},
                       {"cg_kwargs": {"maxiter": True}},
                       {"cg_kwargs": {"rtol": float("nan")}},
                       {"laplacian_kwargs": {"unknown_option": 1}}):
            with self.assertRaises(ValueError):
                estimate_alpha_sparse_cf(image, trimap, **kwargs)
        with self.assertRaises(ValueError):
            estimate_alpha_sparse_cf(image[:, :-1], trimap)

    def test_resource_estimate_depends_on_unknown_area_not_25_times_roi(self):
        t = np.zeros((1000, 1000), np.float32)
        t[:, 490:510], t[:, 510:] = .5, 1
        estimate = estimate_sparse_resources(t)
        self.assertEqual(estimate["estimated_nnz_capacity"], 25*20_000)
        self.assertLess(estimate["additional_working_bytes"], 100_000_000)
        self.assertFalse(estimate["memory_estimate_is_measured_peak"])

    def test_bounded_ichol_is_same_system_not_a_changed_target(self):
        image, t = fixture()
        jacobi, jr = estimate_alpha_sparse_cf(image, t,
                        cg_kwargs={"rtol": 1e-10, "maxiter": 2000}, return_report=True)
        accelerated, ar = estimate_alpha_sparse_cf(image, t,
                        cg_kwargs={"rtol": 1e-10, "maxiter": 2000},
                        budget=SparseCFBudget(preconditioner="ichol"), return_report=True)
        np.testing.assert_allclose(accelerated, jacobi, atol=3e-7)
        self.assertLess(ar["relative_residual_before_clip"], 1.1e-10)
        self.assertEqual(ar["factor_nnz_capacity"], 128*ar["unknown_pixels"])
        self.assertGreater(ar["factor_actual_nnz"], 0)
        self.assertLessEqual(ar["factor_actual_nnz"], ar["factor_nnz_capacity"])
        self.assertEqual(ar["preconditioner_identity"]["discard_threshold"], 1e-4)
        self.assertEqual(ar["additional_working_bytes"]-jr["additional_working_bytes"], 16*ar["factor_nnz_capacity"])

    def test_ichol_receives_explicit_cap_and_failure_does_not_fallback(self):
        image, t = fixture()
        with patch("pymatting.preconditioner.ichol.ichol", side_effect=ValueError("more than max_nnz; private/file/path")) as factor:
            with self.assertRaises(SparseCFError) as raised:
                estimate_alpha_sparse_cf(image, t, budget=SparseCFBudget(preconditioner="ichol"))
        self.assertEqual(raised.exception.detail_code, "bounded_preconditioner_capacity_exceeded")
        self.assertNotIn("private", str(raised.exception))
        kwargs = factor.call_args.kwargs
        self.assertEqual(kwargs["max_nnz"], 128*np.count_nonzero(t == .5))
        self.assertEqual(kwargs["shifts"], [0.0, 1e-4, 1e-3, 1e-2])

    def test_factor_failure_code_is_stable_and_upstream_message_not_exposed(self):
        image, t = fixture()
        with patch("pymatting.preconditioner.ichol.ichol", side_effect=ValueError("private/file/name: not positive")):
            with self.assertRaises(SparseCFError) as raised:
                estimate_alpha_sparse_cf(image, t, budget=SparseCFBudget(preconditioner="ichol"))
        self.assertEqual(raised.exception.detail_code, "preconditioner_factorization_failed")
        self.assertEqual(str(raised.exception), "Bounded preconditioner factorization failed")
        self.assertTrue(raised.exception.__suppress_context__)

    def test_nonconvergence_has_stable_detail_code(self):
        image, t = fixture()
        with self.assertRaisesRegex(SparseCFError, "did not converge") as raised:
            estimate_alpha_sparse_cf(image, t, cg_kwargs={"maxiter": 1, "rtol": 1e-10})
        self.assertEqual(raised.exception.detail_code, "iterative_solver_did_not_converge")

    def test_ichol_missing_dependency_never_falls_back_to_jacobi(self):
        import sys
        image, t = fixture()
        with patch.dict(sys.modules, {"pymatting.preconditioner.ichol": None}):
            with self.assertRaisesRegex(RuntimeError, "explicitly installed"):
                estimate_alpha_sparse_cf(image, t, budget=SparseCFBudget(preconditioner="ichol"))

    def test_known_change_check_is_chunked_without_float_gathers(self):
        class NoBooleanGather(np.ndarray):
            def __getitem__(self, key):
                if isinstance(key, np.ndarray) and key.dtype == np.bool_:
                    raise AssertionError("No full-mask float gather permitted")
                return super().__getitem__(key)
        t = np.zeros((173, 41), np.float32).view(NoBooleanGather)
        t[20:100] = 1
        t[100:120] = .5
        a = np.asarray(t, dtype=np.float64).copy().view(NoBooleanGather)
        a[5, 6], a[22, 7], a[103, 8], a[170, 9] = .2, .8, .7, .1
        for chunk_rows in (1, 7, 64, 200):
            self.assertEqual(_count_known_changes(a, t, chunk_rows=chunk_rows), 3)


if __name__ == "__main__":
    unittest.main()

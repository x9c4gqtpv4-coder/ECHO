"""Public integration contracts, separate from the core solver's own tests."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.cli import main
from batch_color.mask_edges_cli import load_bound_alpha, save_alpha


def fixture():
    y, x = np.mgrid[:48, :64]
    alpha = np.clip((x-24)/12, 0, 1).astype(np.float32)
    rgb = alpha[..., None]*[.75, .12, .05]+(1-alpha[..., None])*[.1, .3, .6]
    trimap = np.full(alpha.shape, .5, np.float32)
    trimap[:, :20], trimap[:, 40:] = 0, 1
    return Image.fromarray(np.rint(rgb*255).astype(np.uint8)), trimap


def valid_solver(rgb, trimap, **kwargs):
    # Integration double only; no claim of actual alpha accuracy.
    return trimap.copy()


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("scipy", "numba", "pymatting")),
                     "Optional matting integration dependencies absent")
class ComplexEdgeIntegrationTests(unittest.TestCase):
    def make_package(self, d, extra=()):
        im, t = fixture()
        im.save(d/"input.png")
        save_alpha(d/"trimap.png", t, bits=16)
        args = ["mask-refine", "--input", str(d/"input.png"), "--trimap", str(d/"trimap.png"),
                "--quality", "high", "--output-dir", str(d/"out"), *extra]
        with patch("batch_color.mask_edges_hq._solver_factory", return_value=valid_solver):
            status = main(args)
        return im, status, d/"out/mask-report.json"

    def test_v2_cli_parameters_and_bound_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            im, status, path = self.make_package(d, ["--solver-space", "linear", "--context", "8",
                                                   "--max-context", "32", "--memory-mb", "256", "--maxiter", "400"])
            self.assertEqual(status, 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["schema"], "echo.mask-edges.v2")
            self.assertEqual(report["quality_preset"], "high")
            self.assertEqual(report["config"]["solver_space"], "linear")
            self.assertEqual(report["config"]["max_estimated_memory_mb"], 256)
            self.assertEqual(report["config"]["context"], 8)
            self.assertEqual(report["config"]["maxiter"], 400)
            self.assertIsNone(report["overlap_disagreement_max"])
            self.assertFalse(report["accepted"])
            alpha = load_bound_alpha(path, im)
            self.assertEqual(alpha.shape, (48, 64))
            with self.assertRaisesRegex(ValueError, "different image"):
                load_bound_alpha(path, Image.new("RGB", im.size))
            Image.new("L", im.size, 255).save(d/"out/risk.png")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_bound_alpha(path, im)

    def test_blocked_v2_cannot_be_consumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            im, _ = fixture()
            im.save(d/"input.png")
            save_alpha(d/"trimap.png", np.zeros((48, 64), np.float32))
            self.assertEqual(main(["mask-refine", "--input", str(d/"input.png"), "--trimap", str(d/"trimap.png"),
                                   "--quality", "high", "--output-dir", str(d/"out")]), 3)
            with self.assertRaisesRegex(ValueError, "blocked"):
                load_bound_alpha(d/"out/mask-report.json", im)

    def test_v2_package_match_identity_preserves_source_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            im, status, report = self.make_package(d)
            self.assertEqual(status, 0)
            self.assertEqual(main(["match", "--input", str(d/"input.png"), "--reference", str(d/"input.png"),
                                   "--edge-mask-report", str(report), "--reference-edge-mask-report", str(report),
                                   "--strength", "0", "--path", "global", "--output", str(d/"candidate.png")]), 0)
            with Image.open(d/"candidate.png") as candidate:
                np.testing.assert_array_equal(candidate, im)

    def test_base_budget_error_does_not_publish_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _, status, path = self.make_package(d, ["--memory-mb", "32"])
            self.assertEqual(status, 2)
            self.assertFalse(path.exists())
            self.assertFalse((d/"out/foreground16.png").exists())

    def test_balanced_does_not_silently_ignore_hq_controls(self):
        for options in (["--solver-space", "linear"], ["--memory-mb", "256"],
                        ["--solver-backend", "sparse_cf"], ["--max-unknown-pixels", "100"]):
            # Nonexistent paths prove validation happens before input I/O.
            self.assertEqual(main(["mask-refine", "--input", "absent.png", "--prior", "absent-mask.png",
                                   "--output-dir", "absent-output", *options]), 2)

    def test_sparse_cli_runs_real_bounded_solver_and_exports_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            im, status, path = self.make_package(d, ["--solver-backend", "sparse_cf", "--max-unknown-pixels", "2000"])
            self.assertEqual(status, 0)
            report = json.loads(path.read_text())
            self.assertEqual(report["config"]["sparse_preconditioner"], "ichol")
            self.assertEqual(report["config"]["max_solve_unknown_pixels"], 4000)
            diagnostics = report["regions"][0]["solver_diagnostics"]["primary"]
            self.assertLess(diagnostics["relative_residual_before_clip"], 1.1e-7)
            self.assertLessEqual(diagnostics["factor_actual_nnz"], diagnostics["factor_nnz_capacity"])
            self.assertEqual(load_bound_alpha(path, im).shape, (48, 64))

    def test_sparse_unknown_budget_blocks_without_a_cf_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _, status, path = self.make_package(d, ["--solver-backend", "sparse_cf", "--max-unknown-pixels", "1"])
            self.assertEqual(status, 3)
            report = json.loads(path.read_text())
            self.assertEqual(report["solver_calls"], 0)
            self.assertEqual(report["solver_backend"], "sparse_cf")

    def test_invalid_context_fails_before_reading_source(self):
        self.assertEqual(main(["mask-refine", "--input", "absent.png", "--prior", "absent-mask.png",
                               "--quality", "high", "--context", "64", "--max-context", "8",
                               "--output-dir", "absent-output"]), 2)

    def test_comfy_high_and_empty_batch_contract(self):
        from comfyui_echo.edge_node import ECHORefineMask

        class Tensor:
            def __init__(self, a): self.a = a
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.a

        im, t = fixture()
        images = np.asarray(im, np.float32)[None]/255
        prior = (t[None]>.5).astype(np.float32)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(from_numpy=lambda a: a)}):
            with patch("batch_color.mask_edges_hq._solver_factory", return_value=valid_solver):
                a, b, risk, reports = ECHORefineMask().refine(
                    Tensor(images), Tensor(prior), quality="high", solver_space="linear", memory_mb=256)
            np.testing.assert_array_equal(a+b, np.ones_like(a))
            self.assertEqual(json.loads(reports)[0]["schema"], "echo.mask-edges.v2")
            with self.assertRaisesRegex(RuntimeError, "no downstream"):
                ECHORefineMask().refine(Tensor(images), Tensor(prior*0), quality="high")
            with self.assertRaisesRegex(ValueError, "empty batch"):
                ECHORefineMask().refine(Tensor(images[:0]), Tensor(prior[:0]))
            with self.assertRaisesRegex(ValueError, "requires high"):
                ECHORefineMask().refine(Tensor(images), Tensor(prior), solver_space="linear")
            with self.assertRaisesRegex(ValueError, "memory_mb"):
                ECHORefineMask().refine(Tensor(images), Tensor(prior), memory_mb=256)


if __name__ == "__main__":
    unittest.main()

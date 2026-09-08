import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.mask_edges import (EdgeConfig, checked_alpha, load_alpha,
    make_trimap, refine_alpha, composite_linear_delta)
from batch_color.mask_edges_cli import load_bound_alpha, save_alpha


def scene():
    y, x = np.mgrid[:64, :80]
    alpha = np.clip((22-np.sqrt((x-40)**2+(y-32)**2))/3, 0, 1).astype(np.float32)
    rgb = alpha[..., None]*np.array([.8, .15, .1]) + (1-alpha[..., None])*np.array([.1, .4, .8])
    return rgb.astype(np.float32), alpha


def fake_solver(rgb, trimap, **kwargs):
    return np.clip((rgb[..., 0]-.1)/.7, 0, 1)


class MaskEdgeContractTests(unittest.TestCase):
    def test_explicit_float_range_geometry_and_finite(self):
        for value in (np.ones((4, 5))*255, np.full((4, 5), np.nan),
                      np.ones((5, 4)), np.ones((4, 5, 1))):
            with self.assertRaises(ValueError):
                checked_alpha(value, (4, 5))

    def test_16bit_png_roundtrip_preserves_precision(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.linspace(0, 1, 1200, dtype=np.float32).reshape(30, 40)
            p = Path(d)/"mask.png"
            save_alpha(p, a, bits=16)
            out = load_alpha(p, (40, 30))
            self.assertLess(float(np.max(np.abs(out-a))), 1/65535)
            self.assertGreater(len(np.unique(out)), 255)
            with self.assertRaises(ValueError):
                load_alpha(p, (30, 40))

    def test_rgb_and_jpeg_masks_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for mode, ext in (("RGB", "png"), ("L", "jpg")):
                p = Path(d)/f"mask.{ext}"
                Image.new(mode, (20, 20)).save(p)
                with self.assertRaises(ValueError):
                    load_alpha(p, (20, 20))

    def test_marks_can_correct_enclosed_hole(self):
        prior = np.zeros((64, 64), np.float32)
        prior[8:56, 8:56] = 1
        hole = np.zeros_like(prior)
        hole[28:36, 28:36] = 1
        t = make_trimap(prior, band=4, sure_background=hole)
        self.assertEqual(t[32, 32], 0)
        self.assertEqual(t[26, 32], .5)
        self.assertEqual(t[18, 18], 1)

    def test_conflicting_and_soft_marks_rejected(self):
        a = np.zeros((32, 32), np.float32)
        for kwargs in ({"sure_background": a+1, "sure_foreground": a+1},
                       {"unknown": a+.5}):
            with self.assertRaises(ValueError):
                make_trimap(a, **kwargs)

    def test_band_parameters_validated(self):
        for band in (0, 65, 1.5, True):
            with self.assertRaises(ValueError):
                make_trimap(np.zeros((32, 32)), band=band)

    def test_tiles_retain_constraints_and_recover_synthetic_alpha(self):
        rgb, truth = scene()
        t = make_trimap((truth>.5).astype(float), band=5)
        a, risk, report = refine_alpha(rgb, t, EdgeConfig(tile=32, overlap=8, context=8), _solver=fake_solver)
        np.testing.assert_allclose(a, truth, atol=1e-6)
        np.testing.assert_array_equal(a[t != .5], t[t != .5])
        self.assertEqual(report["quality_status"], "review")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["semantic_alignment"], "unverified")
        self.assertEqual(report["unresolved_pixels"], 0)

    def test_resource_exhaustion_blocks_not_success(self):
        rgb, truth = scene()
        t = make_trimap((truth>.5).astype(float), band=5)
        _, risk, report = refine_alpha(rgb, t, EdgeConfig(max_solve_pixels=1), _solver=fake_solver)
        self.assertEqual(report["quality_status"], "blocked")
        self.assertGreater(report["unresolved_pixels"], 0)
        self.assertEqual(risk.max(), 1)

    def test_solver_failure_and_nonfinite_result_block(self):
        rgb, truth = scene()
        t = make_trimap((truth>.5).astype(float), band=5)
        for solver in (lambda *a, **kw: np.full(truth.shape, np.nan),
                       lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("failed"))):
            _, _, report = refine_alpha(rgb, t, _solver=solver)
            self.assertEqual(report["quality_status"], "blocked")

    def test_no_known_fg_or_bg_rejected(self):
        rgb, truth = scene()
        for t in (np.zeros_like(truth), np.ones_like(truth), truth*0+.5):
            with self.assertRaises(ValueError):
                refine_alpha(rgb, t, _solver=fake_solver)

    def test_low_contrast_is_review_not_confident_truth(self):
        rgb, truth = scene()
        rgb[:] = .5
        t = make_trimap((truth>.5).astype(float), band=5)
        _, risk, report = refine_alpha(rgb, t, _solver=lambda i, t, **kw: t)
        self.assertIn("low_local_fg_bg_contrast", report["review_reasons"])
        self.assertGreater(risk.max(), 0)
        self.assertFalse(report["accepted"])

    def test_missing_dependency_fails_explicitly(self):
        rgb, truth = scene()
        with patch("batch_color.mask_edges._matting_solver", side_effect=RuntimeError("not installed")):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                refine_alpha(rgb, make_trimap(truth))

    def test_redundant_contextless_tiles_keep_warning_not_false_unresolved(self):
        t = np.full((64, 80), .5, dtype=np.float32)
        t[:, :8], t[:, 40:] = 0, 1
        rgb = np.full((64, 80, 3), .5, np.float32)
        a, _, report = refine_alpha(rgb, t, EdgeConfig(tile=32, overlap=24, context=8, max_context=8),
                                   _solver=lambda i, t, **kw: t)
        self.assertEqual(report["unresolved_pixels"], 0)
        self.assertEqual(report["patch_errors"], [])
        self.assertTrue(report["patch_warnings"])
        self.assertEqual(report["quality_status"], "review")

    def test_linear_delta_identity_and_protection_exact(self):
        rgb, alpha = scene()
        f, b = np.full_like(rgb, .7), np.full_like(rgb, .2)
        out = composite_linear_delta(rgb, alpha, f, b, f, b)
        np.testing.assert_array_equal(out, rgb)
        protected = np.zeros_like(alpha)
        protected[10:30, 10:30] = 1
        out = composite_linear_delta(rgb, alpha, f, b, f*.8, b*1.1, protect=protected)
        np.testing.assert_array_equal(out[protected == 1], rgb[protected == 1])

    def test_physical_delta_has_no_double_alpha(self):
        _, alpha = scene()
        f = np.ones((*alpha.shape, 3), np.float32)*.8
        b = np.ones_like(f)*.1
        original = alpha[..., None]*f+(1-alpha[..., None])*b
        bt = b+.2
        out = composite_linear_delta(original, alpha, f, b, f, bt)
        expected = alpha[..., None]*f+(1-alpha[..., None])*bt
        np.testing.assert_allclose(out, expected, atol=1e-7)

    def test_cli_package_bound_to_pixels_and_hashes(self):
        from batch_color.cli import main
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rgb, truth = scene()
            image = Image.fromarray(np.rint(rgb*255).astype(np.uint8))
            image.save(d/"input.png")
            save_alpha(d/"prior.png", (truth>.5).astype(float))
            args = ["mask-refine", "--input", str(d/"input.png"), "--prior", str(d/"prior.png"), "--output-dir", str(d/"out")]
            with patch("batch_color.mask_edges._matting_solver", return_value=fake_solver), patch("batch_color.mask_edges.version", return_value="test"):
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 2)  # refuse overwriting another result
            report = d/"out/mask-report.json"
            loaded = load_bound_alpha(report, image)
            self.assertEqual(loaded.shape, truth.shape)
            match_args = ["match", "--input", str(d/"input.png"), "--reference", str(d/"input.png"),
                          "--edge-mask-report", str(report), "--reference-edge-mask-report", str(report),
                          "--strength", "0", "--path", "global", "--output", str(d/"candidate.png")]
            self.assertEqual(main(match_args), 0)
            np.testing.assert_array_equal(np.asarray(Image.open(d/"candidate.png")), np.asarray(image))
            payload = json.loads(Path(str(d/"candidate.png")+".report.json").read_text())
            self.assertEqual(payload["mask_backend"], "image-bound-cpu-matting")
            with self.assertRaisesRegex(ValueError, "different image"):
                load_bound_alpha(report, Image.new("RGB", image.size, "black"))
            Image.new("L", image.size).save(d/"out/foreground16.png")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_bound_alpha(report, image)

    def test_comfy_node_keeps_exact_per_pose_contract(self):
        from comfyui_echo.edge_node import ECHORefineMask
        from types import SimpleNamespace
        import sys

        class Tensor:
            def __init__(self, value): self.value = value
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.value

        rgb, truth = scene()
        with patch.dict(sys.modules, {"torch": SimpleNamespace(from_numpy=lambda a: a)}):
            with self.assertRaisesRegex(ValueError, "per-image"):
                ECHORefineMask().refine(Tensor(rgb[None]), Tensor(np.stack([truth, truth])))
            with patch("batch_color.mask_edges._matting_solver", return_value=fake_solver), patch("batch_color.mask_edges.version", return_value="test"):
                a, b, risk, report = ECHORefineMask().refine(Tensor(rgb[None]), Tensor(truth[None]))
            np.testing.assert_allclose(a+b, 1)
            self.assertFalse(json.loads(report)[0]["accepted"])
            with patch("batch_color.mask_edges.refine_alpha", return_value=(truth, truth, {"quality_status": "blocked"})):
                with self.assertRaisesRegex(RuntimeError, "no downstream"):
                    ECHORefineMask().refine(Tensor(rgb[None]), Tensor(truth[None]))

    def test_vision_cli_passes_canonical_size_and_image(self):
        from batch_color.cli import main
        from batch_color.masking import MaskResult
        rgb, truth = scene()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            im = Image.fromarray(np.rint(rgb*255).astype(np.uint8))
            im.save(d/"source.png")
            mask = Image.fromarray(np.rint((1-truth)*255).astype(np.uint8))
            with patch("batch_color.masking.resolve_background_mask", autospec=True,
                       return_value=MaskResult(mask, "vision")) as native:
                with patch("batch_color.mask_edges._matting_solver", return_value=fake_solver), patch("batch_color.mask_edges.version", return_value="test"):
                    self.assertEqual(main(["mask-refine", "--input", str(d/"source.png"), "--vision", "--output-dir", str(d/"out")]), 0)
                self.assertEqual(native.call_args.args[1], im.size)
                self.assertEqual(native.call_args.kwargs["canonical_image"].size, im.size)

    def test_invalid_region_mask_rejected_even_identity(self):
        from batch_color.sku_pipeline import RegionPlan, RegionStats, apply_region_plans
        stats = RegionStats(100, [1, 2, 3, 4, 5, 6, 7], 0., 0., 0.)
        image = Image.new("RGB", (32, 32))
        for mask in (Image.new("L", (16, 32)), Image.new("I;16", (32, 32)), Image.new("RGB", (32, 32))):
            plan = RegionPlan("test", mask, stats, stats, 1., 10., 10.)
            with self.assertRaisesRegex(ValueError, "exact-size"):
                apply_region_plans(image, [plan])

    @unittest.skipUnless(importlib.util.find_spec("pymatting"), "optional CPU matting not installed")
    def test_real_cf_solver_on_known_synthetic_alpha(self):
        rgb, truth = scene()
        t = make_trimap((truth>.5).astype(float), band=5)
        alpha, _, report = refine_alpha(rgb, t)
        unknown = t == .5
        self.assertEqual(report["quality_status"], "review")
        self.assertLess(float(np.mean(np.abs(alpha[unknown]-truth[unknown]))), .02)


if __name__ == "__main__":
    unittest.main()

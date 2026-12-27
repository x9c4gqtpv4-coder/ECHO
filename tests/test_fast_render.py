import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.fast_render import apply_region_plans_fast, try_render_float
from batch_color.renderer_v2 import FloatRegionPlan, render_base
from batch_color.sku_pipeline import RegionPlan, RegionStats, apply_region_plans
from batch_color.transfer import _bounded_luminance_curve


S = RegionStats(5000, (.03, .10, .22, .46, .60, .83, .96), -.016, .012, 0)
T = RegionStats(5000, (.04, .14, .27, .41, .72, .94, 1.0), .021, -.015, 0)


class FallbackTests(unittest.TestCase):
    def test_missing_library_uses_reference_and_still_checks_masks(self):
        image = Image.new("RGB", (20, 20), (60, 100, 55))
        mask = Image.new("L", image.size, 255)
        plan = RegionPlan("background", mask, S, T, .78, .1, .035)
        with patch.dict(os.environ, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
            actual, report = apply_region_plans_fast(image, [plan])
            expected, reference = apply_region_plans(image, [plan])
            self.assertEqual(actual.tobytes(), expected.tobytes())
            self.assertEqual(report, reference)
            self.assertIsNone(try_render_float(None, None, None))
            with self.assertRaises(ValueError):
                apply_region_plans_fast(image, [RegionPlan("bad", image, S, S, 0, 0, 0)])


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "Apple toolchain")
class NativeRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        library = Path(temporary.name) / "libecho_render.dylib"
        source = Path(__file__).resolve().parents[1] / "tools/fast_render.c"
        subprocess.run(["xcrun", "clang", "-O3", "-std=c11", "-ffp-contract=off",
                        "-dynamiclib", str(source), "-o", str(library)], check=True)
        use_library = patch.dict(os.environ, {"ECHO_RENDER_LIBRARY": str(library)})
        use_library.start()
        cls.addClassCleanup(use_library.stop)

    def test_quantized_rgb_matches_legacy_across_soft_edges_and_thresholds(self):
        rng = np.random.default_rng(70)
        pixels = rng.integers(0, 256, (258, 256, 3), dtype=np.uint8)
        pixels[0, :, :] = np.arange(256)[:, None]
        image = Image.fromarray(pixels)
        m = np.broadcast_to(np.arange(256, dtype=np.uint8), pixels.shape[:2])
        for other in (None, 255 - m, m):
            plans = [RegionPlan("background", Image.fromarray(m), S, T, .78, .1, .035)]
            if other is not None:
                plans.append(RegionPlan("person", Image.fromarray(other), T, S, .58, .06, .02))
            expected, before = apply_region_plans(image, plans)
            with patch("batch_color.fast_render.apply_region_plans", side_effect=AssertionError("fallback")):
                actual, after = apply_region_plans_fast(image, plans)
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1, rtol=0)
            self.assertEqual(before["editable_pixels"], after["editable_pixels"])
            self.assertLessEqual(abs(before["newly_clipped_pixels"]-after["newly_clipped_pixels"]), 1)
            self.assertEqual(after["unauthorized_changed_pixels"], 0)
            if other is None:
                np.testing.assert_array_equal(np.asarray(actual)[:, :2], pixels[:, :2])

    def test_repeated_colors_keep_both_masks_and_clip_counts_separate(self):
        tile = np.array([[[0,0,0],[232,45,245],[2,13,4],[104,85,90],
                          [104,85,90],[104,85,90],[104,85,90],[251,238,218]]], np.uint8)
        m = np.array([[255,255,255,255,255,0,0,0]], np.uint8)
        n = np.array([[0,0,0,255,0,255,0,255]], np.uint8)
        def render(repeats):
            image, a, b = [Image.fromarray(np.tile(x, (repeats,)+(1,)*(x.ndim-1))) for x in (tile,m,n)]
            return apply_region_plans_fast(image,[RegionPlan("bg",a,S,T,.78,.1,.035),
                                                   RegionPlan("person",b,T,S,.58,.06,.02)])
        expected, baseline = render(1)
        actual, info = render(9001)
        np.testing.assert_array_equal(actual, np.tile(np.asarray(expected),(9001,1,1)))
        for key in ("editable_pixels", "newly_clipped_pixels", "unauthorized_changed_pixels"):
            self.assertEqual(info[key], baseline[key]*9001)

    def test_protected_noncontiguous_float_and_fine_alpha_keep_precision(self):
        rng = np.random.default_rng(21)
        rgb = rng.random((149, 313, 3), dtype=np.float32)[:, ::-1]
        mask = rng.random(rgb.shape[:2], dtype=np.float32)[:, ::-1]
        protection = np.zeros_like(mask)
        protection[:10] = 1
        protection[10:20] = .5
        mask[:, :7] = 0
        p = FloatRegionPlan("person", mask, S, T, .58, .06, .02)
        x, y = _bounded_luminance_curve(S.l_quantiles, T.l_quantiles)
        curves = [(p, mask, x, y, .02, -.02, False)]
        for protect in (None, protection):
            with patch.dict(os.environ, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
                expected, reference = render_base(rgb, [p], protected_mask=protect)
            actual, clipped, count = try_render_float(rgb, curves, protect)
            self.assertEqual(count, reference["editable_pixels"])
            self.assertLessEqual(abs(clipped - reference["gamut_clipped_pixels"]), 1)
            np.testing.assert_allclose(actual, expected, atol=1/65535, rtol=0)
            np.testing.assert_array_equal(actual[:, :7], rgb[:, :7])
            if protect is not None:
                np.testing.assert_array_equal(actual[:10], rgb[:10])

    def test_malformed_buffers_do_not_reach_native_code(self):
        image = Image.new("RGB", (20, 20))
        bad_mask = Image.new("L", (19, 20))
        for target in (S, T):
            with self.assertRaises(ValueError):
                apply_region_plans_fast(image, [RegionPlan("bad", bad_mask, S, target, 1, .1, .04)])
        rgb = np.zeros((20, 20, 3), dtype=np.float32)
        m = np.ones(rgb.shape[:2], dtype=np.float32)
        p = FloatRegionPlan("person", m, S, T, .58, .06, .02)
        x, y = _bounded_luminance_curve(S.l_quantiles, T.l_quantiles)
        for mask, curve, protect in [(m, y[:1], m), (m[1:], y, m), (m, y, m[:, 1:])]:
            with self.assertRaises(ValueError):
                try_render_float(rgb, [(p, mask, x, curve, .02, -.02, False)], protect)

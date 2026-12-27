"""Analytic foreground/background mixtures. The old transform is the oracle off contour."""
import os
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from batch_color.edge_detail import refine_person_mask
from batch_color.edge_mix import EdgeMix
from batch_color.fast_render import apply_region_plans_fast
from batch_color.sku_pipeline import RegionPlan, RegionStats


def stats(level):
    return RegionStats(4000, tuple(level + i*.02 for i in range(-3, 4)), 0., 0., 0.)


class EdgeMixTests(unittest.TestCase):
    def setUp(self):
        a = np.zeros((128, 176), np.uint8)
        a[:, :80] = 255
        a[:, 80:84] = [204, 153, 102, 51]
        self.source = Image.fromarray(np.repeat((220-a.astype(float)/255*170).round()
                                                 .astype(np.uint8)[..., None], 3, axis=2))
        self.edge = EdgeMix()
        self.mask, _ = refine_person_mask(self.source, a, radius=20, capture=self.edge.capture)
        self.bg = RegionPlan("background", ImageOps.invert(self.mask), stats(.89), stats(.65), .78, .10, .035)
        self.fg = RegionPlan("person", self.mask, stats(.32), stats(.57), .58, .06, .02)

    def test_render_separates_colour_shifts_only_in_mixed_pixels(self):
        for plans in ([self.bg], [self.bg, self.fg]):
            default, _ = apply_region_plans_fast(self.source, plans)
            mixed, report = apply_region_plans_fast(self.source, plans, edge_mix=self.edge)
            a = np.asarray(self.mask)
            clear = (a == 0) | (a == 255)
            np.testing.assert_array_equal(np.asarray(default)[clear], np.asarray(mixed)[clear])
            if len(plans) == 1:
                np.testing.assert_array_equal(np.asarray(mixed)[a==255], np.asarray(self.source)[a==255])
            d = np.asarray(default, np.float32)
            expected = d[0,0]*(a[...,None]/255.)+d[0,-1]*(1-a[...,None]/255.)
            err = lambda v: np.abs(np.asarray(v)[~clear]-expected[~clear]).mean()
            self.assertLess(err(mixed), .55*err(default))
            self.assertLess(err(mixed), 1.1)
            self.assertGreater(report["edge_mix"]["evaluated_pixels"], 0)
            self.assertEqual(report["unauthorized_changed_pixels"], 0)
            with patch.dict(os.environ, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
                portable, _ = apply_region_plans_fast(self.source, plans, edge_mix=self.edge)
            np.testing.assert_allclose(mixed, portable, atol=1, rtol=0)

    def test_identity_or_conflicting_evidence_leaves_pixels_untouched(self):
        plan = RegionPlan("background", self.bg.mask, stats(.9), stats(.9), .78, .10, .035)
        identical, _ = apply_region_plans_fast(self.source, [plan], edge_mix=self.edge)
        self.assertEqual(self.source.tobytes(), identical.tobytes())
        alien = Image.new("RGB", self.source.size, (0, 210, 45))
        old, _ = apply_region_plans_fast(alien, [self.bg])
        result, _ = apply_region_plans_fast(alien, [self.bg], edge_mix=self.edge)
        self.assertEqual(old.tobytes(), result.tobytes())

    def test_no_supported_grid_never_makes_up_colour(self):
        empty = EdgeMix()
        empty.capture(None, np.asarray(self.mask), np.zeros((34,46,9), np.float32), 4)
        old, _ = apply_region_plans_fast(self.source, [self.bg])
        result, _ = apply_region_plans_fast(self.source, [self.bg], edge_mix=empty)
        self.assertEqual(old.tobytes(), result.tobytes())

    def test_negligible_coverage_is_unchanged(self):
        weak = RegionPlan("background", self.bg.mask, stats(.89), stats(.51), .003, .1, .02)
        result, _ = apply_region_plans_fast(self.source, [weak], edge_mix=self.edge)
        np.testing.assert_array_equal(result, self.source)

    def test_odd_sizes_and_untrusted_tiles_are_portable(self):
        rng = np.random.default_rng(7)
        for h, w, step in ((123, 189, 4), (23, 116, 3), (37, 47, 1), (111, 12, 9)):
            bg = rng.integers(0, 256, (h, w), np.uint8)
            rgb = np.repeat(np.rint(50+170*bg.astype(float)/255).astype(np.uint8)[...,None], 3, axis=2)
            image = Image.fromarray(rgb)
            fields = np.zeros(((h+step-1)//step+2, (w+step-1)//step+2, 9), np.float32)
            fields[..., :3], fields[..., 3:6], fields[..., -1] = 220, -170, 1
            fields *= rng.random((*fields.shape[:2], 1), dtype=np.float32)
            mix = EdgeMix()
            mix.capture(None, 255-bg, fields, step)
            plan = RegionPlan('background', Image.fromarray(bg), stats(.89), stats(.65), .78, .10, .035)
            result, status = apply_region_plans_fast(image, [plan], edge_mix=mix)
            with patch.dict(os.environ, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
                portable, other = apply_region_plans_fast(image, [plan], edge_mix=mix)
            np.testing.assert_allclose(result, portable, atol=1, rtol=0)
            self.assertEqual(status['edge_mix']['evaluated_pixels'], other['edge_mix']['evaluated_pixels'])
            self.assertGreater(status['edge_mix']['evaluated_pixels'], 0)

    def test_malformed_grid_does_not_reach_renderer(self):
        for grid, step in ((np.zeros((3, 3, 9)), 4), (np.zeros((9, 12, 9)), 0)):
            with self.assertRaises(ValueError):
                EdgeMix().capture(None, np.asarray(self.mask), grid, step)
        for channel, value in ((0, np.inf), (4, np.nan), (6, -1), (8, 2)):
            fields = np.zeros((34,46,9), np.float32)
            fields[..., -1] = 1
            fields[0, 0, channel] = value
            with self.assertRaises(ValueError):
                EdgeMix().capture(None, np.asarray(self.mask), fields, 4)

    def test_non_complementary_masks_cannot_enable_editing(self):
        plans = [replace(self.bg, strength=0),
                 replace(self.fg, mask=Image.new("L", self.mask.size, 0))]
        for env in ({}, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
            with patch.dict(os.environ, env):
                with self.assertRaisesRegex(ValueError, "complementary"):
                    apply_region_plans_fast(self.source, plans, edge_mix=self.edge)

    def test_opposing_curves_can_cancel_on_mixed_rgb_but_not_on_endpoints(self):
        source = Image.new('RGB', (16, 16), (135,)*3)
        fields = np.zeros((6,6,9),np.float32)
        fields[..., :3], fields[..., 3:6], fields[..., -1] = 220, -170, 1
        mix = EdgeMix()
        mix.capture(None, np.full((16,16),127,np.uint8), fields, 4)
        plans = [RegionPlan('background',Image.new('L',source.size,128),stats(.7),stats(.4),.8,.1,0),
                 RegionPlan('person',Image.new('L',source.size,127),stats(.5),stats(.8),.8,.1,0)]
        for env in ({}, {"ECHO_RENDER_LIBRARY": "/missing/echo.dylib"}):
            with patch.dict(os.environ, env):
                result, report = apply_region_plans_fast(source,plans,edge_mix=mix)
                self.assertNotEqual(result.tobytes(),source.tobytes())
                self.assertFalse(report['no_op'])
                self.assertIsNone(report['no_op_reason'])

    def test_unusually_large_mixed_area_keeps_base_and_marks_for_review(self):
        a = np.full((1250,1250), 103, np.uint8)
        fields = np.zeros((127,127,9),np.float32)
        fields[..., -1] = 1
        mix = EdgeMix()
        mix.capture(None, a, fields, 10)
        plan = RegionPlan("background",Image.fromarray(255-a),stats(.89),stats(.65),.78,.1,.035)
        src = np.full((1250,1250,3), 113, np.uint8)
        out = src.copy()
        status = mix.apply(src, out, [plan], apply_region_plans_fast)
        self.assertIn('edge_excessive_mixture',status['review_reasons'])
        np.testing.assert_array_equal(out,src)

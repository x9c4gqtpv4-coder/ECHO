import json
import unittest

import numpy as np
from PIL import Image, ImageFilter

from batch_color.edge_detail import cutout_layers, refine_person_alpha, refine_person_mask


def _scene(foreground=(31, 43, 51), background=(214, 219, 217)):
    """One opaque panel, a missed strand, a thin strap and a slit in the hem."""
    y, x = np.ogrid[:147, :193]
    edge = 92 + 3 * np.sin(y / 21)
    truth = np.clip(edge + .5 - x, 0, 1).astype(np.float32)
    strand = (y == 40) & (x >= edge) & (x < edge + 9)
    strap = (y >= 80) & (y <= 81) & (x >= edge) & (x < edge + 8)
    slit = (y == 120) & (x < edge) & (x > edge - 8)
    truth[strand], truth[strap], truth[slit] = .67, 1, 0
    fg, bg = np.asarray(foreground), np.asarray(background)
    rgb = np.rint(bg + (fg - bg) * truth[..., None]).astype(np.uint8)
    prior = Image.fromarray((x < edge - 2).astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(1.5))
    return rgb, truth, prior, strand, strap, slit


class EdgeDetailTests(unittest.TestCase):
    def test_omitted_wisps_strap_and_negative_space(self):
        rgb, truth, prior, strand, strap, slit = _scene()
        alpha, report = refine_person_alpha(Image.fromarray(rgb), prior, radius=20)
        baseline = np.asarray(prior) / 255
        self.assertLess(np.abs(truth - alpha).sum(), .15 * np.abs(truth - baseline).sum())
        self.assertLess(np.abs(alpha[strand] - .67).mean(), .12)
        self.assertGreater(alpha[strap].mean(), .85)
        self.assertLess(alpha[slit].mean(), .1)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertTrue(np.all((0 <= alpha) & (alpha <= 1)))
        np.testing.assert_array_equal(alpha[:, :52], baseline[:, :52])
        np.testing.assert_array_equal(alpha[:, 137:], baseline[:, 137:])
        self.assertGreater(report["changed_pixels"], 0)
        self.assertFalse(report["accepted"])
        json.dumps(report, allow_nan=False)

    def test_knit_highlights_and_interior_ribs_do_not_punch_holes(self):
        rgb = np.full((180, 220, 3), 215, np.uint8)
        rgb[:, :120] = 175
        rgb[:, 80:106:3] = 215
        prior = np.zeros((180, 220), np.uint8)
        prior[:, :120] = 255
        alpha, _ = refine_person_mask(rgb, prior, radius=60)
        np.testing.assert_array_equal(np.asarray(alpha)[:, :106], 255)

    def test_inward_rib_is_opaque_but_real_gap_is_background(self):
        rgb = np.full((160, 180, 3), 224, np.uint8)
        rgb[:, :100] = 112
        rgb[15:61, 97] = 154
        rgb[98:135, 97] = 224
        prior = np.zeros((160, 180), np.uint8)
        prior[:, :100] = 255
        alpha, _ = refine_person_mask(rgb, prior, radius=20)
        self.assertTrue(np.all(np.asarray(alpha)[20:55,97] == 255))
        self.assertLess(np.mean(np.asarray(alpha)[103:130,97]), 15)

    def test_transparent_export_removes_mixed_edge_halo_without_changing_alpha(self):
        alpha = np.zeros((160, 180), np.float32)
        alpha[:, :80] = 1
        alpha[:, 80:84] = [.8, .6, .4, .2]
        rgb = np.repeat(np.rint(212-144*alpha)[...,None],3,axis=2).astype(np.uint8)
        prior = np.rint(255*alpha).astype(np.uint8)
        (clean, matte), _ = cutout_layers(rgb, prior)
        normal, _ = refine_person_mask(rgb, prior)
        np.testing.assert_array_equal(normal, matte)
        a = np.asarray(matte, np.float32)/255
        error = lambda data: np.abs(a*np.asarray(data)[:,:,0] - 68*alpha).sum()
        self.assertLess(error(clean), .45*error(rgb))
        np.testing.assert_array_equal(np.asarray(clean)[a==1], rgb[a==1])

    def test_equal_lightness_and_light_cloth_edges(self):
        # First pair has nearly identical Rec.709 luma but distinct hues.
        for fg, bg in [((202, 50, 50), (20, 92, 169)), ((183, 183, 184), (203, 204, 205))]:
            rgb, truth, prior, *_ = _scene(fg, bg)
            before = np.asarray(prior, np.float32) / 255
            saved = before.copy()
            alpha, _ = refine_person_alpha(rgb, before, radius=20)
            self.assertLess(np.abs(truth-alpha).sum(), .25 * np.abs(truth-before).sum())
            np.testing.assert_array_equal(saved, before)

    def test_ambiguous_local_boundary_preserves_prior(self):
        rgb, _, prior, *_ = _scene((125, 124, 122), (126, 123, 123))
        rgb[:, :40], rgb[:, 150:] = 0, 255
        alpha, report = refine_person_alpha(rgb, prior, radius=20)
        np.testing.assert_array_equal(alpha, np.asarray(prior, np.float32) / 255)
        self.assertEqual(report["supported_pixels"], 0)

    def test_soft_strands_without_local_opaque_samples(self):
        y, x = np.ogrid[:96, :221]
        offsets = x - 150 - 4*np.sin(y/16)
        distance = np.minimum(np.abs(offsets), np.abs(offsets-12))
        strands = distance <= .5
        truth = np.maximum(x < 60, .78*strands)
        rgb = np.rint(208 - truth[..., None]*np.array([35, 86, 108])).astype(np.uint8)
        prior = np.maximum(x < 60, .16*np.exp(-(distance/5.6)**2)).astype(np.float32)
        alpha, _ = refine_person_alpha(rgb, prior, radius=18)
        self.assertGreater(alpha[strands].mean(), .58)
        self.assertLess(np.abs(alpha-truth).sum(), .35 * np.abs(prior-truth).sum())

    def test_byte_output_matches_float_on_noncontiguous_inputs(self):
        rgb, _, prior, *_ = _scene()
        rgb = rgb[:, ::-1]
        prior = np.asarray(prior)[:, ::-1]
        alpha, _ = refine_person_alpha(rgb, prior, radius=15)
        mask, _ = refine_person_mask(rgb, prior, radius=15)
        self.assertEqual(mask.mode, "L")
        np.testing.assert_array_equal(mask, np.rint(alpha*255).astype(np.uint8))

    def test_background_weave_does_not_become_foreground(self):
        y, x = np.ogrid[:192, :192]
        prior = np.broadcast_to(x < 96, (192, 192)).astype(np.float32)
        value = np.where(prior, 40 + 60*((y//6) % 2), 190 + 60*((x+y) % 2))
        rgb = np.repeat(value.astype(np.uint8)[..., None], 3, axis=-1)
        alpha, _ = refine_person_alpha(rgb, prior, radius=20)
        np.testing.assert_array_equal(alpha, prior)

    def test_missing_class_and_out_of_band_details_are_not_invented(self):
        rgb, _, prior, *_ = _scene()
        rgb[:, 165] = rgb[:, 10]
        alpha, _ = refine_person_alpha(rgb, prior, radius=20)
        self.assertEqual(alpha[:, 165].max(), 0.)
        for p in [0., .5, 1.]:
            a = np.full(rgb.shape[:2], p, np.float32)
            alpha, _ = refine_person_alpha(rgb, a)
            np.testing.assert_array_equal(alpha, a)

    def test_reject_invalid_colour_geometry_values_and_radius(self):
        rgb, _, prior, *_ = _scene()
        for raw in [np.asarray(prior)[:, 1:], prior.convert("P"), rgb,
                    np.full(rgb.shape[:2], np.nan), np.full(rgb.shape[:2], 1.1)]:
            with self.assertRaises(ValueError):
                refine_person_alpha(rgb, raw)
        for raw in [Image.fromarray(rgb).convert("YCbCr"), rgb.astype(np.float32), rgb[:, :, 0]]:
            with self.assertRaises(ValueError):
                refine_person_alpha(raw, prior)
        for radius in [True, 2, 999, 12.5]:
            with self.assertRaises(ValueError):
                refine_person_alpha(rgb, prior, radius=radius)

"""Known RGB mixtures at the production grid spacing, with no ML dependency."""
import unittest

import numpy as np
from PIL import Image, ImageFilter

from batch_color.edge_detail import cutout_layers, refine_person_alpha, refine_person_mask


def _edge(inset=0):
    y, x = np.ogrid[:240, :360]
    edge = 180 + .12 * (y - 120) + 2 * np.sin(y / 20)
    truth = np.clip(edge + .5 - x, 0, 1)
    prior = Image.fromarray((x < edge-inset).astype(np.uint8) * 255)
    return y, x, edge, truth, prior.filter(ImageFilter.GaussianBlur(1.3))


def _image(coverage):
    return np.rint([221, 215, 200] - coverage[..., None] * [194, 180, 152]).astype(np.uint8)


class EdgeSamplingTests(unittest.TestCase):
    def test_wide_fine_bundle_uses_only_uniform_distant_background(self):
        y, x = np.ogrid[:180, :420]
        d = x-220-9*np.sin(y/35)
        bundle = np.abs(d) < 65
        fibres = ((np.abs(d+7*np.sin(y/16)) % 12) < 4) & bundle
        truth = np.maximum(x < 64, fibres*.76)
        rgb = np.rint(208 - truth[...,None]*[35,86,108]).astype(np.uint8)
        prior = np.maximum(x < 64, .25*bundle).astype(np.float32)
        alpha, _ = refine_person_alpha(rgb, prior, radius=20)
        self.assertLess(alpha[bundle & ~fibres].mean(), .025)
        self.assertLess(np.abs(alpha[fibres]-.76).mean(), .15)
        # Conflicting support on both sides must not invent a hair colour.
        mixed = np.where(bundle[...,None], rgb, np.where((d > 0)[...,None], 65, 208)).astype(np.uint8)
        ambiguous, _ = refine_person_alpha(mixed, prior, radius=20)
        np.testing.assert_array_equal(ambiguous[np.abs(d)<12], prior[np.abs(d)<12])

    def test_quiet_pale_on_pale_restores_strand_and_strap_in_both_directions(self):
        y, x, edge, truth, prior = _edge(inset=2)
        strand = (y == 71) & (x >= edge) & (x < edge + 9)
        strap = (y >= 95) & (y <= 96) & (x >= edge) & (x < edge + 8)
        truth[strand], truth[strap] = .67, 1.
        rgb = np.rint([214, 219, 217] + truth[..., None] * [7, 6, 7]).astype(np.uint8)
        for scene in (rgb, 255-rgb):
            alpha, _ = refine_person_alpha(scene, prior, radius=20)
            self.assertGreater(alpha[strap].mean(), .87)
            self.assertLess(np.abs(alpha[strand] - .67).mean(), .12)
            self.assertLess(alpha[truth == 0].mean(), .001)

    def test_weak_edges_are_marked_for_review_and_equal_colours_cannot_add_detail(self):
        _, _, _, _, prior = _edge()
        rgb = np.full((prior.height, prior.width, 3), 128, np.uint8)
        mask, report = refine_person_mask(rgb, prior)
        np.testing.assert_array_equal(mask, prior)
        self.assertIn("edge_low_contrast", report['review_reasons'])
        _, report = refine_person_mask(rgb, Image.new('L', prior.size, 127))
        self.assertIn("edge_missing_support", report['review_reasons'])

    def test_periodic_backdrop_preserves_soft_strands_without_importing_checks(self):
        y, x, edge, truth, prior = _edge(inset=2)
        strands = ((y % 14) == 4) & (x >= edge) & (x < edge + 8)
        truth[strands] = .68
        for size in (4, 6, 11):
            bg = [214, 219, 217] - 90 * (((x//size+y//size)%2)[..., None])
            rgb = np.rint(bg + truth[..., None] * ([31, 43, 51]-bg)).astype(np.uint8)
            a, _ = refine_person_alpha(rgb, prior, radius=20)
            self.assertLess(np.abs(a[strands]-.68).mean(), .18)
            self.assertLess(a[x > edge+1][truth[x > edge+1] == 0].max(), .06)

    def test_opaque_solid_on_sparse_background_ribs_does_not_import_weave(self):
        y, x, edge, truth, prior = _edge()
        rib = (x+y) % 5 == 2
        exterior = rib & (x > edge+2) & (x < edge+70)
        truth[exterior] = .69
        a, _ = refine_person_alpha(_image(truth), prior, radius=20)
        self.assertLess(a[exterior].mean(), .08)

    def test_stable_high_contrast_cutout_does_not_keep_original_backdrop_twice(self):
        prior = np.zeros((160, 180), np.uint8)
        prior[:, :80] = 255
        prior[:, 80:85] = [220, 180, 128, 80, 40]
        alpha = prior / 255.
        rgb = np.repeat(np.rint(246-225*alpha)[..., None], 3, axis=2).astype(np.uint8)
        (clean, matte), _ = cutout_layers(rgb, prior)
        mixed = (prior > 0) & (prior < 255)
        coverage = np.asarray(matte)[mixed] / 255.
        for base in (0, 127, 255):
            expected = alpha[mixed]*21 + (1-alpha[mixed])*base
            actual = np.asarray(clean)[mixed, 0]*coverage + (1-coverage)*base
            self.assertLess(np.abs(actual - expected).mean(), 2.)

    def test_field_capture_receives_final_matte_and_projection_grid(self):
        _, _, _, truth, prior = _edge()
        rgb = _image(truth)
        captured = []
        mask, report = refine_person_mask(rgb, prior, radius=20,
                                         capture=lambda *data: captured.append(data))
        self.assertEqual(len(captured), 1)
        source, out, fields, step = captured[0]
        np.testing.assert_array_equal(source, rgb.reshape(-1, 3))
        np.testing.assert_array_equal(out, mask)
        self.assertEqual(fields.shape, (62, 92, 9))
        self.assertEqual(step, 4)
        self.assertEqual(report['review_reasons'], [])

    def test_missed_shoulder_does_not_contaminate_backdrop(self):
        _, x, edge, truth, prior = _edge(inset=27)
        missing = (x > edge-27) & (x < edge-1)
        for rgb in (_image(truth), _image(1-truth)):
            a, _ = refine_person_alpha(rgb, prior, radius=60)
            self.assertLess(np.abs(a-truth)[missing].mean(), .02)
            self.assertLess(a[x > edge+2].max(), .01)

    def test_strands_in_a_background_sample_are_recovered_locally(self):
        y, x, edge, truth, prior = _edge()
        offset = 12 + 10*((y//8) % 3)
        distance = np.abs(x - edge - offset - 6*np.sin(y/14))
        strands = np.clip(2-distance, 0, 1)*.61
        truth = np.maximum(strands, truth)
        a, _ = refine_person_alpha(_image(truth), prior, radius=60)
        self.assertLess(np.abs(a-truth)[strands > 0].mean(), .045)
        self.assertLess(a[x > edge+45].max(), .01)

    def test_faint_proposal_guides_a_thin_strand_without_leaving_its_halo(self):
        y, x = np.ogrid[:240, :384]
        d = np.abs(x - 234 - 9*np.sin(y/29))
        truth = np.maximum(x < 50, .78*(d < .65))
        rgb = np.rint(215 - truth[..., None]*[57, 102, 131]).astype(np.uint8)
        prior = np.maximum(x < 50, .11*np.exp(-(d/7)**2)).astype(np.float32)
        a, _ = refine_person_alpha(rgb, prior, radius=60)
        self.assertGreater(a[d < .65].mean(), .60)
        self.assertLess(np.abs(a-truth).sum(), .27*np.abs(prior-truth).sum())
        # A uniform background with the very same weak proposal has no strand.
        a, _ = refine_person_alpha(np.full_like(rgb, 215), prior, radius=60)
        np.testing.assert_array_equal(a, prior)

    def test_soft_prior_cannot_imply_an_impossible_hair_color(self):
        # A 117-count contrast over a 210-count backdrop needs alpha >= 117/210
        # even for pure black. A very weak segmentation must not erase it.
        prior = np.zeros((40, 35), np.uint8)
        rgb = np.full((*prior.shape, 3), 210, np.uint8)
        for width in (1, 2):
            prior[:,17:17+width] = 25
            rgb[:,17:17+width] = [140,104,93]
            for scene in (rgb, 255-rgb):
                result, _ = refine_person_alpha(scene, prior, radius=5)
                # A one-pixel strand has only five supporting grid samples,
                # so the final estimate blends the physical bound with the prior.
                value = result[5:-5,17].mean()
                if width == 1:
                    self.assertGreater(value, (117/210 + 25/255)/2)
                else:
                    self.assertAlmostEqual(value, 117/210, delta=.02)
                self.assertEqual(result[:,16].max(), 0)

    def test_periodic_texture_cannot_alias_with_grid_samples(self):
        y, x, edge, truth, prior = _edge()
        rib = (x+y) % 4 == 1
        exterior = rib & (x > edge+2) & (x < edge+70)
        interior = rib & (x < edge-20) & (x > edge-45)
        colour = truth.copy()
        colour[exterior], colour[interior] = .61, .12
        a, _ = refine_person_alpha(_image(colour), prior, radius=60)
        self.assertLess(a[exterior].mean(), .08)
        np.testing.assert_array_equal(a[interior], 1)

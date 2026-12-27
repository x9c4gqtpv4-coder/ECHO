from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageOps

from batch_color.color_metrics import measure_region_pair
from batch_color.fast_render import apply_region_plans_fast
from batch_color.sku_pipeline import RegionPlan, region_stats


class GarmentMatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        arr = np.full((160, 160, 3), [210, 205, 198], np.uint8)
        arr[20:140, 24:136] = [68, 62, 75]
        self.image = Image.fromarray(arr)
        self.person = Image.new('L', self.image.size)
        self.person.paste(255, (20, 16, 140, 144))
        self.garment = Image.new('L', self.image.size)
        self.garment.paste(255, (36, 32, 124, 128))
        self.mask = self.root / 'garment.png'
        self.garment.save(self.mask)
        pstats = region_stats(self.image, self.person)
        bstats = region_stats(self.image, ImageOps.invert(self.person))
        self.plans = [RegionPlan('background', ImageOps.invert(self.person), bstats, bstats, .78, .1, .035),
                      RegionPlan('person', self.person, pstats, pstats, .58, .06, .02)]
        target = np.full((128, 128, 3), [78, 61, 73], np.float32) / 255
        self.standard = target, np.ones((128, 128), np.float32)

    def run_match(self, **kw):
        from batch_color.garment_match import render_garment
        return render_garment(self.image, self.plans, None, self.mask, self.standard, kw.get('strength', 1.))

    def test_explicit_small_garment_match_improves_and_keeps_outside_exact(self):
        result, report = self.run_match()
        p = report['garment_calibration']
        self.assertEqual(p['status'], 'applied', p)
        a, b = np.asarray(self.image), np.asarray(result)
        self.assertTrue(np.array_equal(a[np.asarray(self.garment) == 0], b[np.asarray(self.garment) == 0]))
        self.assertGreater(int(np.any(a != b, axis=2).sum()), 0)
        self.assertLess(p['candidate']['delta_e00_median'], p['base']['delta_e00_median'])
        self.assertFalse(p['physical_product_color_verified'])

    def test_zero_strength_returns_exact_base_and_does_not_claim_applied(self):
        base, _ = apply_region_plans_fast(self.image, self.plans)
        result, report = self.run_match(strength=0)
        self.assertEqual(result.tobytes(), base.tobytes())
        self.assertEqual(report['garment_calibration']['status'], 'withheld')

    def test_missing_empty_small_and_background_crossing_masks_fail_closed(self):
        for box in [None, (45, 45, 49, 49), (0, 0, 160, 160)]:
            m = Image.new('L', self.image.size)
            if box:
                m.paste(255, box)
            m.save(self.mask)
            result, report = self.run_match()
            base, _ = apply_region_plans_fast(self.image, self.plans)
            self.assertEqual(result.tobytes(), base.tobytes())
            self.assertEqual(report['garment_calibration']['status'], 'withheld')

    def test_background_only_plans_cannot_authorize_garment(self):
        from batch_color.garment_match import render_garment
        output, report = render_garment(self.image, self.plans[:1], None, self.mask, self.standard, 1.)
        self.assertEqual(report['garment_calibration']['status'], 'withheld')
        self.assertEqual(output.tobytes(), self.image.tobytes())

    def test_extreme_reference_withdraws_all_garment_correction(self):
        self.standard = np.full((128, 128, 3), [.1, .9, .2], np.float32), self.standard[1]
        result, report = self.run_match()
        self.assertEqual(report['garment_calibration']['status'], 'withheld')
        self.assertEqual(result.tobytes(), self.image.tobytes())

    def test_unchanged_evidence_is_not_claimed_as_improvement(self):
        self.standard = np.full((128, 128, 3), [68, 62, 75], np.float32) / 255, self.standard[1]
        result, report = self.run_match()
        self.assertEqual(result.tobytes(), self.image.tobytes())
        self.assertEqual(report['garment_calibration']['status'], 'withheld')

    def test_nonfinite_or_unbounded_standard_and_strength_rejected(self):
        for value in [np.nan, -1., 1.1, True]:
            with self.assertRaises(ValueError):
                self.run_match(strength=value)
        for value in [np.nan, -1., 1.1]:
            self.standard = np.full((128, 128, 3), value, np.float32), np.ones((128, 128), np.float32)
            with self.assertRaises(ValueError):
                self.run_match()

    def test_unmeasurable_standard_is_withheld(self):
        self.standard = self.standard[0], np.zeros_like(self.standard[1])
        result, report = self.run_match()
        self.assertEqual(report['garment_calibration']['status'], 'withheld')
        self.assertEqual(result.tobytes(), self.image.tobytes())

    def test_fit_success_cannot_hide_heldout_colour_regression(self):
        target = np.full((128, 128, 3), [78, 61, 73], np.float32) / 255
        y, x = np.ogrid[:128, :128]
        target[((x // 16 + y // 16) % 2) == 1] = np.array([57, 65, 76], np.float32) / 255
        self.standard = target, self.standard[1]
        result, report = self.run_match()
        data = report['garment_calibration']
        self.assertEqual(data['status'], 'withheld')
        self.assertIn('heldout', data['reason'])
        self.assertEqual(result.tobytes(), self.image.tobytes())

    def test_skin_coloured_selection_needs_review_for_unrelated_target(self):
        rgb = np.array(self.image)
        rgb[np.asarray(self.garment) > 0] = [190, 140, 112]
        self.image = Image.fromarray(rgb)
        self.standard = np.full((128, 128, 3), [145, 146, 150], np.float32) / 255, self.standard[1]
        result, report = self.run_match()
        data = report['garment_calibration']
        self.assertEqual(data['status'], 'withheld')
        self.assertEqual(data['reason'], 'skin_colour_conflict_requires_mask_review')
        self.assertEqual(result.tobytes(), self.image.tobytes())

    def test_soft_reviewed_mask_is_applied_once_and_never_crosses_subject(self):
        mask = np.array(self.garment)
        mask[44:50, 36:124] = 128
        Image.fromarray(mask).save(self.mask)
        result, report = self.run_match()
        self.assertEqual(report['garment_calibration']['status'], 'applied')
        original, changed = np.asarray(self.image), np.asarray(result)
        self.assertTrue(np.array_equal(original[mask == 0], changed[mask == 0]))
        # The same original pixel receives a smaller change at the soft authority.
        self.assertLess(np.linalg.norm(changed[46, 40].astype(float)-original[46, 40]),
                        np.linalg.norm(changed[60, 40].astype(float)-original[60, 40]))

    def test_output_only_uses_original_colour_endpoint_not_base_recolouring(self):
        from dataclasses import replace
        source = self.plans[1].source
        shifted = replace(source, a_median=source.a_median + .012, b_median=source.b_median + .01)
        self.plans[1] = replace(self.plans[1], target=shifted)
        base, _ = apply_region_plans_fast(self.image, self.plans)
        self.standard = np.full((128, 128, 3), [68, 62, 75], np.float32) / 255, self.standard[1]
        result, report = self.run_match()
        self.assertEqual(report['garment_calibration']['status'], 'applied')
        a, b, original = np.asarray(result), np.asarray(base), np.asarray(self.image)
        core = np.asarray(self.garment) == 255
        self.assertTrue(np.array_equal(a[core], original[core]))
        self.assertTrue(np.array_equal(a[~core], b[~core]))

    def test_mismatched_mask_dimensions_and_missing_file_block(self):
        Image.new('L', (24, 24), 255).save(self.mask)
        with self.assertRaises(ValueError):
            self.run_match()
        self.mask.unlink()
        with self.assertRaises(ValueError):
            self.run_match()

    def test_extremely_translucent_manual_mask_is_not_an_edit_authority(self):
        Image.new('L', self.image.size, 128).save(self.mask)
        result, report = self.run_match()
        self.assertEqual(report['garment_calibration']['status'], 'withheld')
        self.assertEqual(result.tobytes(), self.image.tobytes())

    def test_all_unauthorised_pixels_retain_the_normal_edge_mix_result(self):
        from dataclasses import replace
        from batch_color.garment_match import render_garment

        class Edges:
            def apply(self, source, result, plans, renderer, **kw):
                result[0, 0] = [91, 92, 93]
                return {'changed_pixels': 1, 'review_reasons': []}

        p = self.plans[1]
        self.plans[1] = replace(p, target=replace(p.target, a_median=p.target.a_median + .006))
        base, _ = apply_region_plans_fast(self.image, self.plans, edge_mix=Edges())
        output, report = render_garment(self.image, self.plans, Edges(), self.mask, self.standard, 1.)
        self.assertEqual(report['garment_calibration']['status'], 'applied')
        unauthorised = np.asarray(self.garment) == 0
        self.assertTrue(np.array_equal(np.asarray(output)[unauthorised], np.asarray(base)[unauthorised]))
        self.assertEqual(output.getpixel((0, 0)), (91, 92, 93))


if __name__ == '__main__':
    unittest.main()

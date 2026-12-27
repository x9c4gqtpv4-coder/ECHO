import ctypes
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from batch_color import foreground


class ObjectProposalTests(TestCase):
    def setUp(self):
        self.mask = Image.new('L', (176, 216))
        ImageDraw.Draw(self.mask).polygon(
            [(20, 40), (67, 20), (88, 42), (109, 20), (156, 40),
             (151, 119), (136, 110), (136, 190), (40, 190), (40, 110), (25, 119)], 255)
        self.image = Image.new('RGB', self.mask.size, 'ivory')
        self.image.paste('maroon', (0, 0, *self.image.size), self.mask)

    def propose(self, mask, image=None):
        def run(_, width, height, dest):
            self.assertTrue(foreground._VISION_LOCK.locked())
            self.assertEqual((width, height), mask.size)
            ctypes.memmove(dest, mask.tobytes(), width * height)
            return 0

        image = image or self.image
        with patch.object(foreground, 'vision_kernel', return_value=run):
            return foreground.maybe_object_proposal(image, Image.new('L', image.size, 11))

    def test_single_contrasting_product_and_odd_dimensions(self):
        mask, backend = self.propose(self.mask)
        self.assertEqual((mask.tobytes(), backend), (self.mask.tobytes(), 'vision_object'))
        image = self.image.resize((1601, 1707))
        proposed, _ = self.propose(self.mask.resize((801, 854)), image)
        self.assertEqual((proposed.mode, proposed.size), ('L', image.size))

    def test_existing_person_never_infers_again(self):
        with patch.object(foreground, 'vision_kernel', side_effect=AssertionError):
            self.assertIsNone(foreground.maybe_object_proposal(self.image, self.mask))

    def test_automatic_frame_dust_removed_only_away_from_subject(self):
        # A weak rim on the raw model output spreads on enlargement.
        for turns in range(4):
            prior = np.zeros((80, 128), np.uint8)
            prior[0, :] = 2
            prior[0, 9] = 7
            prior[:21, 53:63] = 255    # garment crossing the crop
            prior[6:13, 83] = 24        # faint strand near the border
            prior[0:6, 83] = 3
            prior[23, 19] = 1           # no global threshold
            expected = prior.copy()
            expected[0, :41] = expected[0, 96:] = 0
            desired = np.rot90(expected, turns)
            raw = np.rot90(prior, turns)
            def stub(_, width, height, dest):
                ctypes.memmove(dest, raw.tobytes(), width * height)
                return 0
            with patch.object(foreground, 'vision_kernel', return_value=stub):
                image = Image.new("RGB", raw.shape[::-1])
                mask = np.asarray(foreground._vision_mask(image, object_mask=False))
            np.testing.assert_array_equal(mask, desired)

    def test_small_automatic_mask_and_opaque_crop_are_untouched(self):
        for w, h, value in [(4, 8, 5), (74, 39, 255)]:
            def stub(_, width, height, dest):
                ctypes.memset(dest, value, width * height)
                return 0
            with patch.object(foreground, 'vision_kernel', return_value=stub):
                m = foreground._vision_mask(Image.new('RGB', (w, h)), object_mask=False)
            self.assertEqual(m.getextrema(), (value, value))

    def test_verified_extension_fills_one_missing_sleeve_only(self):
        short = self.mask.copy()
        ImageDraw.Draw(short).rectangle((0,0,39,215),0)
        extra = self.mask.copy()
        ImageDraw.Draw(extra).rectangle((159,45,171,80),255)
        with patch.object(foreground, '_vision_mask', return_value=extra):
            fixed = foreground._recover_extension(self.image, short)
        self.assertEqual(fixed.getpixel((31,74)), 255)
        self.assertEqual(fixed.getpixel((165,61)), 0)
        self.assertEqual(fixed.getpixel((71,123)), 255)
        self.assertEqual(short.getpixel((31,74)), 0)
        with patch.object(foreground, '_vision_mask', return_value=Image.new('L', self.mask.size, 255)):
            self.assertIsNone(foreground._recover_extension(self.image, short))
        with patch.object(foreground, '_vision_mask', return_value=None):
            self.assertIsNone(foreground._recover_extension(self.image, short))

    def test_complete_subject_and_separate_prop_skip_second_model(self):
        image = self.image.copy()
        ImageDraw.Draw(image).rectangle((2,40,9,92), 'maroon')
        with patch.object(foreground, '_vision_mask', side_effect=AssertionError):
            self.assertIsNone(foreground._recover_extension(self.image, self.mask))
            self.assertIsNone(foreground._recover_extension(image, self.mask))

    def test_missing_sleeve_is_local_on_gradient_pattern_and_low_contrast(self):
        y, x = np.indices((216, 176))
        short = self.mask.copy()
        ImageDraw.Draw(short).rectangle((0, 0, 39, 215), 0)
        for background, colour in [(70+x, 'maroon'), (65+160*((x//7+y//7)%2), 'maroon'),
                                   (x*0+221, (211, 210, 214)), (x*0+24, (14, 15, 19))]:
            image = Image.fromarray(background.astype(np.uint8)).convert('RGB')
            image.paste(colour, (0, 0, *image.size), self.mask)
            with patch.object(foreground, '_vision_mask', return_value=self.mask) as retry:
                corrected = foreground._recover_extension(image, short)
                self.assertIsNotNone(corrected, colour)
                self.assertEqual(corrected.getpixel((31, 74)), 255)
                self.assertEqual(corrected.getpixel((10, 74)), 0)
                retry.assert_called_once()
            with patch.object(foreground, '_vision_mask', side_effect=AssertionError):
                self.assertIsNone(foreground._recover_extension(image, self.mask))

    @staticmethod
    def gap_scene():
        prior = Image.new('L', (240, 240))
        ImageDraw.Draw(prior).rectangle((30, 25, 199, 209), 255)
        target = prior.copy()
        ImageDraw.Draw(target).rectangle((67, 48, 82, 187), 0)
        image = Image.new('RGB', prior.size, 'ivory')
        image.paste('maroon', (0, 0, *image.size), target)
        return image, prior, target

    def test_gap_and_missed_side_use_same_second_opinion(self):
        image, prior, target = self.gap_scene()
        ImageDraw.Draw(prior).rectangle((0, 0, 44, 239), 0)
        for transform in (None, Image.Transpose.ROTATE_90):
            args = [im if transform is None else im.transpose(transform) for im in (image, prior, target)]
            report = {}
            with patch.object(foreground, '_vision_mask', side_effect=args[1:]) as detector:
                fixed, _ = foreground.person_proposal(args[0], None, diagnostics=report)
                self.assertEqual(detector.call_count, 2)
                self.assertEqual([c.kwargs['object_mask'] for c in detector.call_args_list], [False, True])
            self.assertCountEqual(report['localized_repairs'], ['clothing_extension', 'interior_gap'])
            self.assertEqual(report.get('review_reasons', []), [])
            np.testing.assert_array_equal(fixed, args[2])

    def test_blocked_gap_requires_corroboration_and_never_guesses(self):
        image, prior, target = self.gap_scene()
        for other in (None, prior, Image.new('L', target.size), target):
            report = {}
            with patch.object(foreground, '_vision_mask', return_value=other) as detector:
                fixed = foreground._recover_extension(image, prior, diagnostics=report)
            detector.assert_called_once()
            if other is not target:
                self.assertIsNone(fixed)
                self.assertIn('suspected_filled_gap', report['review_reasons'])
            else:
                np.testing.assert_array_equal(fixed, target)
            self.assertEqual(prior.getpixel((70, 80)), 255)

    def test_second_opinion_cannot_punch_cuffs_or_unrelated_holes(self):
        image, prior, target = self.gap_scene()
        # A cuff stripe is as light as the backdrop, but narrow and repetitive.
        for x in range(114, 136, 3):
            ImageDraw.Draw(image).line((x, 56, x, 170), fill='ivory')
        other = target.copy()
        ImageDraw.Draw(other).rectangle((112, 56, 126, 170), fill=0)
        with patch.object(foreground, '_vision_mask', return_value=other):
            result = foreground._recover_extension(image, prior)
        np.testing.assert_array_equal(result, target)

    def test_conflicting_object_is_not_silently_accepted(self):
        short = self.mask.copy()
        ImageDraw.Draw(short).rectangle((0, 0, 39, 215), 0)
        for other in (None, short, Image.new('L', short.size, 255)):
            report = {}
            with patch.object(foreground, '_vision_mask', return_value=other):
                result = foreground._recover_extension(self.image, short, diagnostics=report)
            self.assertIsNone(result)
            self.assertIn('suspected_missing_clothing', report['review_reasons'])

    def test_mixed_evidence_preserves_supported_side_and_reports_other_sleeve(self):
        both = self.mask.copy()
        only_left = self.mask.copy()
        ImageDraw.Draw(both).rectangle((0, 0, 39, 215), 0)
        for mask in (both, only_left):
            ImageDraw.Draw(mask).rectangle((137, 0, 175, 215), 0)
        report = {}
        with patch.object(foreground, '_vision_mask', return_value=only_left):
            corrected = foreground._recover_extension(self.image, both, diagnostics=report)
        self.assertEqual(corrected.getpixel((31, 74)), 255)
        self.assertEqual(corrected.getpixel((143, 74)), 0)
        self.assertIn('suspected_missing_clothing', report['review_reasons'])

    def test_object_support_is_insufficient_to_absorb_connected_backdrop(self):
        short = self.mask.copy()
        ImageDraw.Draw(short).rectangle((0, 0, 39, 215), 0)
        extra = self.mask.copy()
        ImageDraw.Draw(extra).rectangle((1, 49, 22, 86), 255)
        report = {}
        with patch.object(foreground, '_vision_mask', return_value=extra):
            corrected = foreground._recover_extension(self.image, short, diagnostics=report)
        self.assertEqual(corrected.getpixel((31, 74)), 255)
        self.assertFalse(np.any(np.asarray(corrected)[np.asarray(self.mask) == 0]))

    def test_opening_connected_to_secondary_overreach_is_withheld(self):
        image, prior, target = self.gap_scene()
        # The secondary mask correctly sees the opening but also eats a
        # connected horizontal tab of maroon fabric.
        ImageDraw.Draw(target).rectangle((82, 85, 137, 106), 0)
        report = {}
        with patch.object(foreground, '_vision_mask', return_value=target):
            corrected = foreground._recover_extension(image, prior, diagnostics=report)
        self.assertIsNone(corrected)
        self.assertIn('suspected_filled_gap', report['review_reasons'])

    def test_full_opening_recovered_across_width_texture_and_contrast(self):
        y, x = np.indices((240, 240))
        for bg, material in [(70+x//2, 'maroon'), (65+160*((x//7+y//7)%2), 'maroon'),
                             (x*0+221, (211, 210, 214))]:
            for width in (16, 30, 40):
                _, prior, _ = self.gap_scene()
                target = prior.copy()
                ImageDraw.Draw(target).rectangle((67, 48, 66+width, 187), 0)
                image = Image.fromarray(bg.astype(np.uint8)).convert('RGB')
                image.paste(material, (0, 0, *image.size), target)
                with patch.object(foreground, '_vision_mask', return_value=target):
                    corrected = foreground._recover_extension(image, prior)
                np.testing.assert_array_equal(corrected, target)

    def test_missing_object_symbol_and_ambiguous_native_result(self):
        for function in (None, lambda *args: 2):
            with patch.object(foreground, 'vision_kernel', return_value=function):
                prior = Image.new('L', self.image.size)
                self.assertIsNone(foreground.maybe_object_proposal(self.image, prior))

    def test_reject_uncertain_cropped_and_partial_masks(self):
        self.assertIsNone(self.propose(self.mask.point(lambda x: x * .7)))
        for bounds in [(0, 30, 60, 115), (77, 87, 82, 94), (40, 60, 136, 189)]:
            mask = Image.new('L', self.mask.size)
            ImageDraw.Draw(mask).rectangle(bounds, 255)
            self.assertIsNone(self.propose(mask))
        self.assertIsNone(self.propose(self.mask, Image.new('RGB', self.mask.size, 'ivory')))

    def test_reject_panels_even_if_one_instance_claims_all_or_one_item(self):
        items = Image.new('L', self.mask.size)
        for x in (13, 99):
            for y in (14, 124):
                ImageDraw.Draw(items).rectangle((x, y, x + 64, y + 70), 255)
        image = Image.new('RGB', items.size, 'ivory')
        image.paste('maroon', (0, 0, *items.size), items)
        self.assertIsNone(self.propose(items, image))
        ImageDraw.Draw(items).rectangle((85, 0, 175, 215), 0)
        ImageDraw.Draw(items).rectangle((0, 114, 175, 215), 0)
        self.assertIsNone(self.propose(items, image))

    def test_bad_prior_geometry_fails_early(self):
        with self.assertRaises(ValueError):
            foreground.maybe_object_proposal(self.image, Image.new('L', (30, 30)))

    @staticmethod
    def narrow_gap_scene():
        prior = Image.new('L', (900, 1200))
        ImageDraw.Draw(prior).rectangle((170, 80, 730, 1090), 255)
        target = prior.copy()
        ImageDraw.Draw(target).polygon([(490, 320), (507, 430), (501, 790), (489, 870)], 0)
        image = Image.new('RGB', prior.size, (221, 221, 221))
        image.paste((209, 208, 213), (0, 0, *image.size), target)
        return image, prior, target

    def test_thin_gap_survives_coarse_screen_and_requires_independent_support(self):
        image, prior, target = self.narrow_gap_scene()
        for other in (target, prior, None):
            report = {}
            with patch.object(foreground, '_vision_mask', return_value=other) as detector:
                result = foreground._recover_extension(image, prior, diagnostics=report)
            detector.assert_called_once()
            if other is target:
                self.assertIsNotNone(result)
                self.assertLess(result.getpixel((497, 600)), 128)
                self.assertEqual(result.getpixel((450, 600)), 255)
                self.assertEqual(report.get('review_reasons', []), [])
                self.assertIn('interior_gap_fine', report['localized_repairs'])
            else:
                self.assertIsNone(result)
                self.assertIn('suspected_filled_gap', report['review_reasons'])

    def test_fine_gap_screen_does_not_promote_thin_repeated_ribbing(self):
        image, prior, target = self.narrow_gap_scene()
        # The independent detector can be fooled by matching-colour ribs too.
        image.paste((209, 208, 213), (170, 80, 731, 1091))
        false_mask = prior.copy()
        for x in range(460, 550, 6):
            ImageDraw.Draw(image).line((x, 320, x, 870), fill=(221, 221, 221), width=2)
            ImageDraw.Draw(false_mask).line((x, 320, x, 870), fill=0, width=2)
        with patch.object(foreground, '_vision_mask', side_effect=AssertionError):
            self.assertIsNone(foreground._recover_extension(image, prior))

    def test_fine_opening_protects_connected_fabric_and_transposes(self):
        image, prior, target = self.narrow_gap_scene()
        ImageDraw.Draw(target).rectangle((500, 520, 610, 560), 0)
        for transpose in (None, Image.Transpose.ROTATE_90):
            im, a, b = [p if transpose is None else p.transpose(transpose)
                        for p in (image, prior, target)]
            report = {}
            with patch.object(foreground, '_vision_mask', return_value=b):
                fixed = foreground._recover_extension(im, a, diagnostics=report)
            self.assertIsNotNone(fixed)
            if transpose is not None:
                fixed = fixed.transpose(Image.Transpose.ROTATE_270)
            self.assertLess(fixed.getpixel((497, 600)), 128)
            self.assertEqual(fixed.getpixel((580, 540)), 255)
            self.assertEqual(fixed.getpixel((450, 600)), 255)
            self.assertIn('interior_gap_fine', report['localized_repairs'])

    def test_joint_backdrop_colour_protects_rib_beside_an_opening(self):
        image, prior, target = self.narrow_gap_scene()
        # An unrelated patch of the exterior broadens the channel range.
        # The tan rib lies inside the three marginal ranges, but is absent
        # from the local, near-neutral opening.
        image.paste((184, 181, 178), (0, 0, 115, 130))
        image.paste((207, 193, 183), (508, 470, 517, 545))
        false = target.copy()
        false.paste(0, (497, 470, 517, 545))
        false.paste(255, (489, 540, 492, 670))
        for transpose in (None, Image.Transpose.ROTATE_90):
            im, a, b = [p if transpose is None else p.transpose(transpose)
                        for p in (image, prior, false)]
            with patch.object(foreground, '_vision_mask', return_value=b):
                fixed = foreground._recover_extension(im, a)
            self.assertIsNotNone(fixed)
            if transpose is not None:
                fixed = fixed.transpose(Image.Transpose.ROTATE_270)
            self.assertEqual(fixed.getpixel((513, 520)), 255)
            self.assertEqual(fixed.getpixel((497, 520)), 0)
            self.assertEqual(fixed.getpixel((491, 605)), 0)
            self.assertEqual(fixed.getpixel((487, 605)), 255)

    def test_source_slit_requires_local_evidence_and_stays_enclosed(self):
        rgb = Image.new('RGB', (200, 260), (204, 185, 166))
        mask = Image.new('L', rgb.size, 255)
        box = (40, 20, 155, 200)
        slit = (76, 50, 100, 152)
        mask.paste(0, slit)
        self.assertIsNone(foreground.refine_opening(rgb, mask, box))
        rgb.paste((202, 190, 187), (74, 45, 100, 154))
        # An isolated light stripe with the same colour must remain solid.
        rgb.paste((202, 190, 187), (104, 50, 109, 150))
        patch = foreground.refine_opening(rgb, mask, box)
        self.assertIsNotNone(patch)
        self.assertEqual(patch.getpixel((48, 27)), 0)
        self.assertEqual(patch.getpixel((66, 75)), 255)
        rgb.paste((202, 190, 187), (74, 0, 100, 50))
        self.assertIsNone(foreground.refine_opening(rgb, mask, box))

    def test_cutout_and_colour_share_source_gap_and_retain_opaque_rgb(self):
        from batch_color.fast_batch import _layers
        image, prior, target = self.narrow_gap_scene()
        with patch.object(foreground, '_vision_mask', side_effect=[prior, target]*2):
            colour, alpha, report, _ = _layers(image, None, None, True, False, False)
            _, regular, details, _ = _layers(image, None, None, False, False, False)
        self.assertTrue(report.get('source_resolution_gap'))
        self.assertTrue(details.get('source_resolution_gap'))
        self.assertEqual(alpha.tobytes(), regular.tobytes())
        solid = np.asarray(alpha) == 255
        np.testing.assert_array_equal(np.asarray(colour)[solid], np.asarray(image)[solid])

    def test_large_solid_material_does_not_run_second_model(self):
        image, prior, _ = self.narrow_gap_scene()
        image.paste((209, 208, 213), (170, 80, 731, 1091))
        with patch.object(foreground, '_vision_mask', side_effect=AssertionError):
            self.assertIsNone(foreground._recover_extension(image, prior))

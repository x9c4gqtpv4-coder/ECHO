"""Controlled contracts for optional outdoor matching, not real-photo acceptance.

All illumination shifts below are defined in display-linear sRGB. They are not
claims about recovering a camera exposure, physical reflectance, or RAW detail.
Paired surfaces are supplied explicitly; these tests do not certify segmentation.
"""

import unittest

import numpy as np
from PIL import Image

from batch_color.color import linear_to_srgb, srgb_to_linear
from batch_color.outdoor import OutdoorAnchor, OutdoorRegion, match_outdoor


_Y = np.asarray([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)


def _image(linear):
    pixels = np.round(np.clip(linear_to_srgb(np.asarray(linear)), 0, 1) * 255)
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def _linear(image):
    return srgb_to_linear(np.asarray(image, dtype=np.float32) / 255)


def _ramp(*, width=128, height=96, gain=1.0, tint=None):
    values = np.tile(np.linspace(0.05, 0.28, width), (height, 1))
    rgb = np.repeat(values[..., None], 3, axis=2)
    if tint is not None:
        rgb *= np.asarray(tint)
    return _image(rgb * gain)


def _mask(size, box=None):
    array = np.zeros((size[1], size[0]), dtype=np.uint8)
    if box is None:
        array[:] = 255
    else:
        x0, y0, x1, y1 = box
        array[y0:y1, x0:x1] = 255
    return Image.fromarray(array, mode="L")


def _region(source, reference, *, name="background", source_mask=None,
            reference_mask=None, source_sample=None, reference_sample=None):
    source_mask = source_mask if source_mask is not None else _mask(source.size)
    reference_mask = reference_mask if reference_mask is not None else _mask(reference.size)
    return OutdoorRegion(
        name=name,
        source_mask=source_mask,
        reference_mask=reference_mask,
        anchors=(OutdoorAnchor(
            name="paired_surface",
            source_mask=source_sample if source_sample is not None else source_mask,
            reference_mask=reference_sample if reference_sample is not None else reference_mask,
            evidence="user_paired_surface",
        ),),
    )


class OutdoorMatchingTests(unittest.TestCase):
    def assert_review_only(self, report):
        self.assertEqual(report["status"], "review")
        self.assertFalse(report["accepted"])

    def test_exact_identity_preserves_every_pixel_and_does_not_approve(self):
        source = _ramp(tint=(1.12, 0.96, 0.86))
        before = np.asarray(source).copy()
        output, report = match_outdoor(source, source.copy(), regions=(_region(source, source),))
        np.testing.assert_array_equal(np.asarray(output), before)
        np.testing.assert_array_equal(np.asarray(source), before)
        self.assertEqual(output.size, source.size)
        self.assertEqual(output.mode, "RGB")
        self.assert_review_only(report)

    def test_zero_strength_is_exact_identity(self):
        source, reference = _ramp(), _ramp(gain=1.25)
        output, report = match_outdoor(
            source, reference, regions=(_region(source, reference),), strength=0,
        )
        np.testing.assert_array_equal(output, source)
        self.assert_review_only(report)

    def test_recovers_positive_and_negative_half_stop_on_unclipped_ramp(self):
        for stops in (-0.5, 0.5):
            with self.subTest(stops=stops):
                source, reference = _ramp(), _ramp(gain=2**stops)
                output, report = match_outdoor(
                    source, reference, regions=(_region(source, reference),), strength=1,
                )
                measured = np.log2((_linear(output) @ _Y) / (_linear(source) @ _Y))
                self.assertAlmostEqual(float(np.median(measured)), stops, delta=0.045)
                error = np.abs(np.asarray(output).astype(int) - np.asarray(reference).astype(int))
                self.assertLessEqual(float(np.median(error)), 2)
                self.assert_review_only(report)

    def test_exposure_and_colour_shift_do_not_double_count_luminance(self):
        tint = np.asarray([1.12, 1.0, 0.86], dtype=np.float32)
        tint /= float(tint @ _Y)
        source = _ramp()
        reference = _ramp(gain=2**0.4, tint=tint)
        output, report = match_outdoor(
            source, reference, regions=(_region(source, reference),), strength=1,
        )
        measured = np.log2((_linear(output) @ _Y) / (_linear(source) @ _Y))
        self.assertAlmostEqual(float(np.median(measured)), 0.4, delta=0.045)
        output_rgb, target_rgb = _linear(output), _linear(reference)
        for channel in (0, 2):
            actual_ratio = np.median(np.log(output_rgb[..., channel] / output_rgb[..., 1]))
            target_ratio = np.median(np.log(target_rgb[..., channel] / target_rgb[..., 1]))
            self.assertAlmostEqual(float(actual_ratio), float(target_ratio), delta=0.025)
        self.assert_review_only(report)

    def test_changing_scene_material_area_does_not_change_paired_surface_result(self):
        materials = ((0.10, 0.22, 0.40), (0.08, 0.19, 0.06), (0.22, 0.20, 0.17))

        def scene(widths, gain):
            rgb = np.empty((96, sum(widths), 3), dtype=np.float32)
            names, masks, left = ("sky", "foliage", "stone"), [], 0
            variation = np.linspace(0.8, 1.2, 96, dtype=np.float32)[:, None, None]
            for width, material in zip(widths, materials):
                rgb[:, left:left + width] = np.asarray(material)[None, None] * variation * gain
                masks.append(_mask((sum(widths), 96), (left, 0, left + width, 96)))
                left += width
            return _image(rgb), tuple(zip(names, masks))

        source, source_samples = scene((32, 64, 32), 1)
        reference_a, samples_a = scene((32, 64, 32), 1.2)
        reference_b, samples_b = scene((80, 32, 16), 1.2)

        def run(reference, samples):
            anchors = tuple(OutdoorAnchor(
                name=name, source_mask=source_mask, reference_mask=reference_mask,
                evidence="user_paired_surface",
            ) for (name, source_mask), (_, reference_mask) in zip(source_samples, samples))
            region = OutdoorRegion("background", _mask(source.size), _mask(reference.size), anchors)
            return match_outdoor(source, reference, regions=(region,), strength=1)[0]

        a, b = np.asarray(run(reference_a, samples_a)), np.asarray(run(reference_b, samples_b))
        self.assertLessEqual(int(np.max(np.abs(a.astype(int) - b.astype(int)))), 1)
        self.assertGreater(float(np.mean(np.abs(a.astype(int) - np.asarray(source).astype(int)))), 4)

    def test_incompatible_sun_and_shade_anchors_preserve_affected_region(self):
        source = _image(np.full((96, 128, 3), 0.18))
        target = np.full((96, 128, 3), 0.18)
        target[:48] *= 2**0.6
        target[48:] *= 2**-0.6
        reference = _image(target)
        anchors = tuple(OutdoorAnchor(
            name=name, source_mask=_mask(source.size, box),
            reference_mask=_mask(reference.size, box), evidence="user_paired_surface",
        ) for name, box in (("sun", (0, 0, 128, 48)), ("shade", (0, 48, 128, 96))))
        region = OutdoorRegion("background", _mask(source.size), _mask(reference.size), anchors)
        output, report = match_outdoor(source, reference, regions=(region,), strength=1)
        np.testing.assert_array_equal(output, source)
        self.assert_review_only(report)

    def test_equal_brightness_but_opposing_colour_evidence_freezes_region(self):
        source = _image(np.full((96, 128, 3), 0.18))
        target = np.empty((96, 128, 3), dtype=np.float32)
        warm, cool = np.array([1.28, 1., .76]), np.array([.76, 1., 1.28])
        warm /= float(warm @ _Y)
        cool /= float(cool @ _Y)
        target[:48], target[48:] = .18*warm, .18*cool
        reference = _image(target)
        measured_y = _linear(reference) @ _Y
        # The contradiction concerns chromaticity, not opposing brightness gains.
        self.assertLess(abs(float(np.log2(np.median(measured_y[:48])/np.median(measured_y[48:])))), .04)
        anchors = tuple(OutdoorAnchor(
            name=name, source_mask=_mask(source.size, box),
            reference_mask=_mask(reference.size, box), evidence="user_paired_surface",
        ) for name, box in (("warm_light", (0, 0, 128, 48)), ("cool_light", (0, 48, 128, 96))))
        region = OutdoorRegion("background", _mask(source.size), _mask(reference.size), anchors)
        output, report = match_outdoor(source, reference, regions=(region,), strength=1)
        np.testing.assert_array_equal(output, source)
        self.assertEqual(report["quality_status"], "limited")
        self.assertFalse(report["regions"][0]["applied"])
        self.assert_review_only(report)

    def test_gamut_compression_preserves_luminance_detail_not_channel_clipping(self):
        from batch_color.outdoor import _GRID, _Y as renderer_y, _map_region

        intensity = np.linspace(.10, .95, 256)
        linear = intensity[None, :, None] * np.array([1., .025, .020])
        # Bounded, strictly increasing exposure-like tone curve plus a strong
        # red tint necessarily sends part of this saturated ramp out of gamut.
        tone = 2.*_GRID/(1.+_GRID)
        model = (tone, np.log2(np.array([.01, .9])), np.array([[.7, -.25], [.7, -.25]]))
        mapped, compression = _map_region(linear, model)
        expected_y = np.interp(linear @ renderer_y, _GRID, tone)
        actual_y = mapped @ renderer_y
        self.assertGreater(int(np.count_nonzero(compression > 1e-6)), 0)
        self.assertTrue(np.all(np.isfinite(mapped)))
        self.assertGreaterEqual(float(mapped.min()), 0.)
        self.assertLessEqual(float(mapped.max()), 1.)
        np.testing.assert_allclose(actual_y, expected_y, atol=2e-12, rtol=0)
        self.assertTrue(np.all(np.diff(actual_y[0]) > 0))
        self.assertFalse(np.any(np.all(mapped >= 1.-1e-9, axis=-1)))
        # The gamut boundary may pin one RGB channel to 1; the luminance must
        # still vary. Requiring every channel to avoid 1 would be incorrect.
        self.assertGreater(float(np.ptp(actual_y[compression > 1e-6])), .05)

    def test_background_only_does_not_touch_person_pixels(self):
        source, reference = _ramp(), _ramp(gain=1.25)
        source_pixels = np.asarray(source).copy()
        source_pixels[20:80, 44:92] = (175, 93, 72)
        source = Image.fromarray(source_pixels, mode="RGB")
        background = np.full((96, 128), 255, dtype=np.uint8)
        background[20:80, 44:92] = 0
        background = Image.fromarray(background, mode="L")
        sample = _mask(source.size, (0, 0, 32, 96))
        region = _region(source, reference, source_mask=background,
                         reference_mask=background, source_sample=sample, reference_sample=sample)
        output, report = match_outdoor(source, reference, regions=(region,), strength=1)
        protected = np.asarray(background) == 0
        np.testing.assert_array_equal(np.asarray(output)[protected], source_pixels[protected])
        self.assertTrue(np.any(np.asarray(output)[~protected] != source_pixels[~protected]))
        self.assert_review_only(report)

    def test_person_and_background_can_need_opposite_exposure_directions(self):
        values = np.linspace(0.08, 0.25, 96, dtype=np.float32)[:, None, None]
        source_linear = np.broadcast_to(values, (96, 128, 3)).copy()
        target_linear = source_linear.copy()
        target_linear[:, :64] *= 2**0.4
        target_linear[:, 64:] *= 2**-0.3
        source, reference = _image(source_linear), _image(target_linear)
        regions = tuple(_region(
            source, reference, name=name,
            source_mask=_mask(source.size, box), reference_mask=_mask(reference.size, box),
        ) for name, box in (("background", (0, 0, 64, 96)), ("person", (64, 0, 128, 96))))
        output, report = match_outdoor(source, reference, regions=regions, strength=1)
        measured = np.log2((_linear(output) @ _Y) / (_linear(source) @ _Y))
        self.assertAlmostEqual(float(np.median(measured[:, :64])), 0.4, delta=0.045)
        self.assertAlmostEqual(float(np.median(measured[:, 64:])), -0.3, delta=0.045)
        reordered, _ = match_outdoor(source, reference, regions=regions[::-1], strength=1)
        np.testing.assert_array_equal(output, reordered)
        self.assert_review_only(report)

    def test_protect_mask_subtracts_authority_including_bright_product(self):
        source, reference = _ramp(), _ramp(gain=1.3)
        source_pixels = np.asarray(source).copy()
        source_pixels[32:72, 40:88] = (255, 253, 245)
        source = Image.fromarray(source_pixels, mode="RGB")
        protect = _mask(source.size, (40, 32, 88, 72))
        sample = _mask(source.size, (0, 0, 128, 24))
        region = _region(source, reference, source_sample=sample, reference_sample=sample)
        output, report = match_outdoor(
            source, reference, regions=(region,), protected_mask=protect, strength=1,
        )
        protected = np.asarray(protect) == 255
        np.testing.assert_array_equal(np.asarray(output)[protected], source_pixels[protected])
        self.assertTrue(np.any(np.asarray(output)[~protected] != source_pixels[~protected]))
        self.assert_review_only(report)

    def test_soft_authorization_has_no_hard_colour_step(self):
        source = _image(np.full((96, 256, 3), 0.18))
        reference = _image(np.full((96, 256, 3), 0.25))
        alpha = np.concatenate((np.zeros(32), np.linspace(0, 255, 160), np.full(64, 255)))
        soft = Image.fromarray(np.tile(alpha, (96, 1)).astype(np.uint8), mode="L")
        sample = _mask(source.size, (208, 0, 256, 96))
        region = _region(source, reference, source_mask=soft, source_sample=sample,
                         reference_sample=sample)
        output, report = match_outdoor(source, reference, regions=(region,), strength=1)
        row = np.asarray(output)[48, :, 0].astype(int)
        self.assertTrue(np.all(np.diff(row) >= 0))
        self.assertLessEqual(int(np.max(np.diff(row))), 2)
        np.testing.assert_array_equal(np.asarray(output)[:, :32], np.asarray(source)[:, :32])
        self.assertGreater(int(row[-1] - row[0]), 10)
        self.assert_review_only(report)

    def test_neutral_ramp_stays_monotone_and_retains_tonal_detail(self):
        source, reference = _ramp(width=512), _ramp(width=512, gain=1.35)
        output, report = match_outdoor(
            source, reference, regions=(_region(source, reference),), strength=1,
        )
        row = np.asarray(output)[48, :, 0].astype(int)
        self.assertTrue(np.all(np.diff(row) >= 0))
        self.assertLessEqual(int(np.max(np.diff(row))), 2)
        # Encoding quantizes the ramp; this checks gross posterization, not a
        # claim that every 8-bit transition is perceptually invisible.
        self.assertGreaterEqual(len(np.unique(row)), int(0.85 * len(np.unique(np.asarray(reference)[48, :, 0]))))
        self.assert_review_only(report)

    def test_tile_size_does_not_change_pixels(self):
        source, reference = _ramp(height=103), _ramp(height=103, gain=1.25, tint=(1.04, 1, 0.96))
        region = _region(source, reference)
        outputs = [match_outdoor(source, reference, regions=(region,), tile_rows=rows)[0]
                   for rows in (1, 17, 256)]
        for output in outputs[1:]:
            np.testing.assert_array_equal(output, outputs[0])


class OutdoorInputContracts(unittest.TestCase):
    def setUp(self):
        self.source, self.reference = _ramp(), _ramp(gain=1.2)

    def test_no_regions_or_no_paired_anchors_cannot_authorize_edit(self):
        full = _mask(self.source.size)
        for regions in ((), (OutdoorRegion("background", full, full, ()),)):
            with self.subTest(regions=regions), self.assertRaises(ValueError):
                match_outdoor(self.source, self.reference, regions=regions)

    def test_unconfirmed_anchor_cannot_authorize_automatic_histogram_matching(self):
        full = _mask(self.source.size)
        anchor = OutdoorAnchor("unconfirmed", full, full)
        region = OutdoorRegion("background", full, full, (anchor,))
        with self.assertRaises(ValueError):
            match_outdoor(self.source, self.reference, regions=(region,))

    def test_fully_clipped_or_tiny_samples_are_not_evidence(self):
        for colour in ((0, 0, 0), (255, 255, 255)):
            clipped = Image.new("RGB", self.source.size, colour)
            with self.subTest(colour=colour), self.assertRaises(ValueError):
                match_outdoor(clipped, self.reference, regions=(_region(clipped, self.reference),))
        tiny = _mask(self.source.size, (0, 0, 4, 4))
        with self.assertRaises(ValueError):
            match_outdoor(self.source, self.reference, regions=(
                _region(self.source, self.reference, source_sample=tiny, reference_sample=tiny),
            ))

    def test_anchor_must_stay_inside_near_opaque_region_core(self):
        left = _mask(self.source.size, (0, 0, 64, 96))
        outside = _mask(self.source.size, (96, 0, 128, 96))
        with self.assertRaises(ValueError):
            match_outdoor(self.source, self.reference, regions=(
                _region(self.source, self.reference, source_mask=left,
                        source_sample=outside, reference_sample=outside),
            ))

    def test_region_overlap_is_rejected_not_blended_twice(self):
        with self.assertRaises(ValueError):
            match_outdoor(self.source, self.reference, regions=(
                _region(self.source, self.reference, name="background"),
                _region(self.source, self.reference, name="person"),
            ))

    def test_masks_require_exact_geometry_and_l_mode(self):
        bad_masks = (Image.new("L", (64, 48), 255), Image.new("RGB", self.source.size, "white"))
        for bad in bad_masks:
            with self.subTest(mode=bad.mode, size=bad.size), self.assertRaises(ValueError):
                match_outdoor(self.source, self.reference, regions=(
                    _region(self.source, self.reference, source_mask=bad),
                ))
            with self.subTest(protect_mode=bad.mode, protect_size=bad.size), self.assertRaises(ValueError):
                match_outdoor(self.source, self.reference, regions=(
                    _region(self.source, self.reference),
                ), protected_mask=bad)

    def test_bad_strength_and_tile_values_raise_instead_of_producing_pixels(self):
        region = _region(self.source, self.reference)
        for strength in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                match_outdoor(self.source, self.reference, regions=(region,), strength=strength)
        for rows in (0, -1):
            with self.subTest(tile_rows=rows), self.assertRaises(ValueError):
                match_outdoor(self.source, self.reference, regions=(region,), tile_rows=rows)


if __name__ == "__main__":
    unittest.main()

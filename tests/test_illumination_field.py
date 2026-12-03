"""Controlled evidence tests; these do not certify real-photo skin or masks."""
import unittest

import numpy as np

from batch_color.color import linear_to_srgb, srgb_to_linear
from batch_color.illumination_field import (
    IlluminationField, SpatialAnchor, apply_illumination_field, fit_illumination_field,
    plan_uniform_skin_correction,
)


Y = np.array([.2126, .7152, .0722])


def target(source, exposure=0., rg=0., bg=0.):
    source = np.asarray(source, dtype=float)
    shifted = source * np.exp2([rg, 0., bg])
    shifted *= (source @ Y) / (shifted @ Y)
    return shifted * 2**exposure


def anchor(x, y, *, exposure=0., rg=0., bg=0., evidence="user_paired_surface"):
    source = np.array([.19, .13, .09])
    return SpatialAnchor(x, y, tuple(source), tuple(target(source, exposure, rg, bg)), evidence)


class IlluminationFieldTests(unittest.TestCase):
    def test_same_brightness_opposite_spatial_casts_are_recovered(self):
        points = [(0., 0.), (1., 0.), (0., 1.), (1., 1.), (.5, .5)]
        plan = fit_illumination_field([
            anchor(x, y, rg=.3*(x-.5), bg=-.2*(x-.5)) for x, y in points
        ])
        linear = np.full((36, 49, 3), [.19, .13, .09], dtype=np.float32)
        source = linear_to_srgb(linear)
        out, report = apply_illumination_field(source, np.ones(source.shape[:2]), plan)
        actual = srgb_to_linear(out)
        for column in (0, 24, 48):
            x = column / 48
            np.testing.assert_allclose(actual[:, column], np.tile(target(linear[0, 0], rg=.3*(x-.5), bg=-.2*(x-.5)), (36, 1)), atol=2e-7)
        np.testing.assert_allclose(actual @ Y, linear @ Y, atol=1e-7)
        self.assertTrue(report["applied"])
        self.assertFalse(report["accepted"])
        self.assertTrue(plan.diagnostics["held_out_validation_available"])

    def test_exposure_separate_from_chroma(self):
        plan = fit_illumination_field([anchor(x, y, exposure=.25, rg=.1, bg=-.1) for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]])
        source = linear_to_srgb(np.full((20, 20, 3), [.2, .1, .08]))
        out, _ = apply_illumination_field(source, np.ones((20, 20)), plan)
        ratio = (srgb_to_linear(out) @ Y) / (srgb_to_linear(source) @ Y)
        np.testing.assert_allclose(ratio, 2**.25, atol=2e-6)

    def test_exact_identity_and_zero_strength(self):
        rng = np.random.default_rng(42)
        source = rng.random((20, 20, 3), dtype=np.float32)
        mask = np.ones((20, 20), dtype=np.float32)
        plan = fit_illumination_field([anchor(x, y) for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]])
        output, _ = apply_illumination_field(source, mask, plan)
        np.testing.assert_array_equal(output, source)
        changed_plan = plan_uniform_skin_correction([.2, .1, .08], [.23, .1, .08], same_subject_confirmed=True)
        output, _ = apply_illumination_field(source, mask, changed_plan, strength=0.)
        np.testing.assert_array_equal(output, source)

    def test_protection_outside_and_unchanged_inputs(self):
        source = np.full((24, 24, 3), [.6, .42, .31], dtype=np.float32)
        mask = np.zeros((24, 24), dtype=np.float32)
        mask[3:20, 4:21] = 1.
        protected = np.zeros_like(mask)
        protected[10:13] = 1.
        old_source, old_mask = source.copy(), mask.copy()
        plan = plan_uniform_skin_correction([.3, .15, .08], [.32, .15, .075], same_subject_confirmed=True)
        out, report = apply_illumination_field(source, mask, plan, protected_mask=protected)
        np.testing.assert_array_equal(out[(mask == 0) | (protected == 1)], source[(mask == 0) | (protected == 1)])
        np.testing.assert_array_equal(source, old_source)
        np.testing.assert_array_equal(mask, old_mask)
        self.assertGreater(np.max(np.abs(out-source)), .001)
        self.assertEqual(report["protected_changed_pixels"], 0)

    def test_uniform_skin_preserves_relative_shading_and_texture(self):
        ramp = .05 + .12 * np.linspace(0, 1, 100)
        ramp[::2] *= 1.03
        linear = np.tile(ramp[None, :, None] * [1.8, 1., .65], (20, 1, 1)).astype(np.float32)
        source = linear_to_srgb(linear)
        plan = plan_uniform_skin_correction([.18, .1, .065], [.17, .1, .069], same_subject_confirmed=True)
        out, _ = apply_illumination_field(source, np.ones((20, 100)), plan)
        np.testing.assert_allclose(srgb_to_linear(out) @ Y, linear @ Y, atol=2e-7)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_unconfirmed_or_different_subject_skin_refused(self):
        for confirmed in (False, "true", 1):
            with self.assertRaises(ValueError):
                plan_uniform_skin_correction([.2, .1, .08], [.22, .1, .08], same_subject_confirmed=confirmed)
        anchors = [anchor(x, y, evidence="semantic_similarity") for x, y in [(0, 0), (1, 0), (0, 1)]]
        with self.assertRaises(ValueError):
            fit_illumination_field(anchors)

    def test_underconstrained_collinear_and_conflicting_samples_refused(self):
        for samples in ([anchor(0, 0), anchor(1, 1)], [anchor(x, x) for x in (0., .5, 1.)], [anchor(0, 0), anchor(1, 0), anchor(0, 1), anchor(0, 0, exposure=.4)]):
            with self.assertRaises(ValueError):
                fit_illumination_field(samples)

    def test_invalid_coordinates_rgb_and_limits_refused(self):
        for bad in (anchor(-1, 0), SpatialAnchor(0, 0, (0, .1, .1), (.1, .1, .1), "user_paired_surface"), SpatialAnchor(0, 0, (.1, .1, .1), (np.nan, .1, .1), "user_paired_surface")):
            with self.assertRaises(ValueError):
                fit_illumination_field([bad, anchor(1, 0), anchor(0, 1)])
        for kwargs in ({"max_exposure_stops": np.nan}, {"max_chroma_stops": -1}, {"max_residual_stops": np.inf}):
            with self.assertRaises(ValueError):
                fit_illumination_field([anchor(0, 0), anchor(1, 0), anchor(0, 1)], **kwargs)

    def test_excess_gain_or_gradient_refused(self):
        with self.assertRaises(ValueError):
            fit_illumination_field([anchor(x, y, exposure=1.) for x, y in [(0, 0), (1, 0), (0, 1)]])
        with self.assertRaises(ValueError):
            fit_illumination_field([anchor(x, y, rg=.6*(x-.5)) for x, y in [(0, 0), (1, 0), (0, 1)]], max_gradient_stops=.2)

    def test_spatial_extrapolation_refuses_whole_region_without_boundary_patch(self):
        plan = fit_illumination_field([anchor(x, y, rg=.1) for x, y in [(.4, .4), (.6, .4), (.4, .6), (.6, .6)]])
        source = np.full((30, 30, 3), .4, dtype=np.float32)
        out, report = apply_illumination_field(source, np.ones((30, 30)), plan)
        np.testing.assert_array_equal(out, source)
        self.assertFalse(report["applied"])
        self.assertIn("SPATIAL_EXTRAPOLATION", report["reasons"])

    def test_insufficient_independent_holdout_is_explicit(self):
        plan = fit_illumination_field([anchor(0, 0), anchor(1, 0), anchor(0, 1)])
        self.assertFalse(plan.diagnostics["held_out_validation_available"])
        self.assertIsNone(plan.diagnostics["leave_one_out_max_residual_stops"])

    def test_skin_large_cast_is_bounded_not_unlimited(self):
        plan = plan_uniform_skin_correction([.2, .1, .08], [.4, .1, .04], same_subject_confirmed=True, max_chroma_stops=.15)
        self.assertTrue(plan.diagnostics["bounded"])
        self.assertLessEqual(float(np.max(np.abs(plan.coefficients[0, 1:]))), .15)

    def test_forged_uniform_skin_plan_cannot_expand_kind_specific_limits(self):
        source = np.full((12, 12, 3), .3, dtype=np.float32)
        for coefficients, exposure, chroma, gradient in (
            ([[.9, 0., 0.], [0., 0., 0.], [0., 0., 0.]], 1., .25, 0.),
            ([[0., .45, 0.], [0., 0., 0.], [0., 0., 0.]], .25, .5, 0.),
            ([[0., .1, 0.], [0., 0., 0.], [0., 0., 0.]], .25, .25, .8),
        ):
            forged = IlluminationField(np.asarray(coefficients), np.empty((0, 2)),
                'uniform_same_subject_skin', exposure, chroma, gradient,
                {'same_subject_confirmed': True})
            with self.assertRaises(ValueError):
                apply_illumination_field(source, np.ones((12, 12)), forged)

    def test_bad_render_inputs_refused(self):
        plan = plan_uniform_skin_correction([.2, .1, .08], [.21, .1, .08], same_subject_confirmed=True)
        source = np.full((8, 8, 3), .5, dtype=np.float32)
        for mask in (np.full((8, 8), np.nan), np.ones((7, 8)), np.full((8, 8), 1.1)):
            with self.assertRaises(ValueError):
                apply_illumination_field(source, mask, plan)
        for strength in (np.nan, -1., 1.1):
            with self.assertRaises(ValueError):
                apply_illumination_field(source, np.ones((8, 8)), plan, strength=strength)

    def test_highlight_overexposure_refuses_entire_residual(self):
        plan = fit_illumination_field([anchor(x, y, exposure=.5) for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]])
        source = np.full((20, 20, 3), .95, dtype=np.float32)
        out, report = apply_illumination_field(source, np.ones((20, 20)), plan)
        np.testing.assert_array_equal(out, source)
        self.assertFalse(report["applied"])
        self.assertIn("EXPOSURE_OUT_OF_DISPLAY_GAMUT", report["reasons"])


if __name__ == "__main__":
    unittest.main()

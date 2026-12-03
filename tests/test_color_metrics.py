import json
import unittest

import numpy as np

from batch_color.color_metrics import delta_e_2000, measure_region_pair, srgb_to_cielab


class ColorMetricsTests(unittest.TestCase):
    def test_srgb_primaries_use_d65_lab(self):
        rgb = np.array([[0., 0., 0.], [1., 1., 1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        expected = [[0, 0, 0], [100, 0, 0], [53.2408, 80.0925, 67.2032],
                    [87.7347, -86.1827, 83.1793], [32.2970, 79.1875, -107.8602]]
        np.testing.assert_allclose(srgb_to_cielab(rgb), expected, atol=2e-3)

    def test_sharma_supplementary_pairs_including_hue_wrap(self):
        # Sharma, Wu & Dalal (2005), published supplementary test data.
        cases = [
            ([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),
            ([50, 3.1571, -77.2803], [50, 0, -82.7485], 2.8615),
            ([50, 2.8361, -74.0200], [50, 0, -82.7485], 3.4412),
            ([50, -1.3802, -84.2814], [50, 0, -82.7485], 1.0000),
            ([50, -1.1848, -84.8006], [50, 0, -82.7485], 1.0000),
            ([50, -0.9009, -85.5211], [50, 0, -82.7485], 1.0000),
            ([50, 0, 0], [50, -1, 2], 2.3669),
            ([50, -1, 2], [50, 0, 0], 2.3669),
            ([50, 2.49, -0.001], [50, -2.49, 0.0009], 7.1792),
            ([50, 2.49, -0.001], [50, -2.49, 0.0010], 7.1792),
            ([50, 2.49, -0.001], [50, -2.49, 0.0011], 7.2195),
            ([50, 2.49, -0.001], [50, -2.49, 0.0012], 7.2195),
            ([50, -0.001, 2.49], [50, 0.0009, -2.49], 4.8045),
            ([50, -0.001, 2.49], [50, 0.0010, -2.49], 4.8045),
            ([50, -0.001, 2.49], [50, 0.0011, -2.49], 4.7461),
            ([50, 2.5, 0], [50, 0, -2.5], 4.3065),
            ([50, 2.5, 0], [73, 25, -18], 27.1492),
            ([50, 2.5, 0], [61, -5, 29], 22.8977),
            ([50, 2.5, 0], [56, -27, -3], 31.9030),
            ([50, 2.5, 0], [58, 24, 15], 19.4535),
            ([50, 2.5, 0], [50, 3.1736, 0.5854], 1.0000),
            ([50, 2.5, 0], [50, 3.2972, 0], 1.0000),
            ([50, 2.5, 0], [50, 1.8634, 0.5757], 1.0000),
            ([50, 2.5, 0], [50, 3.2592, 0.3350], 1.0000),
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
            ([63.0109, -31.0961, -5.8663], [62.8187, -29.7946, -4.0864], 1.2630),
            ([61.2901, 3.7196, -5.3901], [61.4292, 2.2480, -4.9620], 1.8731),
            ([35.0831, -44.1164, 3.7933], [35.0232, -40.0716, 1.5901], 1.8645),
            ([22.7233, 20.0904, -46.6940], [23.0331, 14.9730, -42.5619], 2.0373),
            ([36.4612, 47.8580, 18.3852], [36.2715, 50.5065, 21.2231], 1.4146),
            ([90.8027, -2.0831, 1.4410], [91.1528, -1.6435, 0.0447], 1.4441),
            ([90.9257, -0.5406, -0.9208], [88.6381, -0.8985, -0.7239], 1.5381),
            ([6.7747, -0.2908, -2.4247], [5.8714, -0.0985, -2.2286], 0.6377),
            ([2.0776, 0.0795, -1.1350], [0.9033, -0.0636, -0.5514], 0.9082),
        ]
        a, b, expected = map(np.array, zip(*cases))
        np.testing.assert_allclose(delta_e_2000(a, b), expected, atol=1e-4, rtol=0)
        np.testing.assert_allclose(delta_e_2000(b, a), expected, atol=1e-4, rtol=0)
        np.testing.assert_array_equal(delta_e_2000(a, a), np.zeros(len(cases)))

    def test_srgb_validation_rejects_invalid_samples(self):
        for rgb in [np.array([2., 0., 0.]), np.array([np.nan, 0., 0.]), np.zeros((2, 4))]:
            with self.assertRaises(ValueError):
                srgb_to_cielab(rgb)
        with self.assertRaises(ValueError):
            delta_e_2000([np.inf, 0, 0], [0, 0, 0])

    def test_region_identity_and_exposure_remain_separate(self):
        a = np.full((16, 16, 3), (.5, .35, .25), dtype=np.float32)
        b = np.minimum(a * 1.2, 1.)
        m = np.ones(a.shape[:2])
        same = measure_region_pair(a, a, m, m)
        self.assertEqual(same['status'], 'measured')
        self.assertEqual(same['delta_e00_median'], 0)
        shifted = measure_region_pair(a, b, m, m)
        self.assertGreater(shifted['delta_e00_median'], 1)
        self.assertGreater(shifted['delta_l_median'], 0)
        self.assertFalse(shifted['physical_skin_color_verified'])
        json.dumps(shifted, allow_nan=False)

    def test_unknown_or_clipped_region_is_not_zero_or_pass(self):
        a = np.full((16, 16, 3), .5)
        for mask, rgb in [(np.zeros((16, 16)), a), (np.ones((16, 16)), np.ones_like(a))]:
            report = measure_region_pair(rgb, a, mask, np.ones((16, 16)))
            self.assertEqual(report['status'], 'not_measurable')
            self.assertIsNone(report['delta_e00_median'])

    def test_masks_are_exact_size_finite_and_not_colour_opacity(self):
        a = np.full((16, 16, 3), .5)
        m = np.ones((16, 16))
        for bad in [np.ones((15, 16)), m * np.nan, m * 255]:
            with self.assertRaises(ValueError):
                measure_region_pair(a, a, bad, m)
        self.assertEqual(measure_region_pair(a, a, m*.99, m)['delta_e00_median'], 0)


if __name__ == '__main__':
    unittest.main()

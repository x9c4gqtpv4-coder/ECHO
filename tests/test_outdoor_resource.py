import unittest

from batch_color.outdoor import validate_workload


class OutdoorResourceTests(unittest.TestCase):
    def test_typical_full_resolution_two_region_job_fits_default_budget(self):
        report = validate_workload((3584, 4800), (3584, 4800), 2, 3)
        self.assertIsInstance(report, dict)
        self.assertTrue(report)

    def test_many_full_resolution_anchors_exceed_budget(self):
        with self.assertRaises(ValueError):
            validate_workload((3584, 4800), (3584, 4800), 2, 16)

    def test_excessive_pixels_rejected_even_with_few_anchors(self):
        for size in ((8000, 5000), (1_000_000, 100)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                validate_workload(size, (64, 64), 1, 1)
            with self.subTest(reference_size=size), self.assertRaises(ValueError):
                validate_workload((64, 64), size, 1, 1)

    def test_invalid_geometry_counts_and_tile_settings_are_rejected(self):
        bad = [
            ((0, 100), (100, 100), 1, 1, 256),
            ((100, 100), (100, 100), 0, 1, 256),
            ((100, 100), (100, 100), 3, 1, 256),
            ((100, 100), (100, 100), 1, 0, 256),
            ((100, 100), (100, 100), 1, 1, 0),
            ((100, 100), (100, 100), 1, 1, 4097),
        ]
        for source, reference, regions, anchors, rows in bad:
            with self.subTest(arguments=(source, reference, regions, anchors, rows)), self.assertRaises(ValueError):
                validate_workload(source, reference, regions, anchors, tile_rows=rows)


if __name__ == "__main__":
    unittest.main()

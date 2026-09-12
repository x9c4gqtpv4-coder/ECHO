import unittest

import numpy as np
from PIL import Image

from batch_color.outdoor import OutdoorAnchor, OutdoorRegion, match_outdoor


class OutdoorInternalConflictTests(unittest.TestCase):
    def test_one_flat_source_anchor_cannot_hide_multiple_target_illuminants(self):
        source = Image.new("RGB", (96, 96), (100, 100, 100))
        arr = np.full((96, 96, 3), 100, dtype=np.uint8)
        arr[:32] = 65
        arr[64:] = 155
        target = Image.fromarray(arr)
        full = Image.new("L", source.size, 255)
        region = OutdoorRegion("background", full, full, (
            OutdoorAnchor("one-wall", full, full, "user_paired_surface"),))
        output, report = match_outdoor(source, target, regions=(region,))
        np.testing.assert_array_equal(output, source)
        self.assertEqual(report["quality_status"], "limited")
        self.assertIn("CONFLICTING_SURFACES_OR_MIXED_LIGHT_AT_SAME_BRIGHTNESS", report["review_reasons"])

    def test_limited_region_freezes_shared_soft_edge_against_other_region(self):
        source = Image.new("RGB", (96, 96), (100, 100, 100))
        target_arr = np.full((96, 96, 3), 140, dtype=np.uint8)
        target_arr[:32, :40] = 65
        target_arr[32:64, :40] = 100
        target_arr[64:, :40] = 155
        target = Image.fromarray(target_arr)
        bg = np.zeros((96, 96), dtype=np.uint8)
        bg[:, :40] = 255
        bg[:, 40:56] = 128
        pm = 255-bg
        ba, pa = np.zeros_like(bg), np.zeros_like(bg)
        ba[:, :36] = 255
        pa[:, 60:] = 255
        mask = Image.fromarray
        regions = tuple(OutdoorRegion(name, mask(domain), mask(domain), (
            OutdoorAnchor(name, mask(sample), mask(sample), "user_paired_surface"),))
            for name, domain, sample in (("background", bg, ba), ("person", pm, pa)))
        output, report = match_outdoor(source, target, regions=regions, strength=1.)
        np.testing.assert_array_equal(np.asarray(output)[:, :56], np.asarray(source)[:, :56])
        self.assertGreater(float(np.asarray(output)[:, 60:].mean()), 110.)
        self.assertEqual(report["quality_status"], "limited")

"""Sanity checks for the synthetic evaluation, independent of the solver."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_edge_matrix as matrix


class EdgeMatrixTests(unittest.TestCase):
    def test_disjoint_pose_holdout_and_fixed_geometric_priors(self):
        train = set(matrix.keys("development"))
        test = set(matrix.keys("holdout"))
        self.assertEqual((len(train), len(test)), (36, 12))
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(train | test, set(matrix.keys("all")))
        self.assertFalse({p for m, b, p in train} & {p for m, b, p in test})
        for material in matrix.MATERIALS:
            _, prior, _, truth, band, detail = matrix.fixture(material, "near", "relaxed")
            _, other, _, alpha, _, _ = matrix.fixture(material, "pattern", "relaxed")
            np.testing.assert_array_equal(alpha, truth)
            np.testing.assert_array_equal(prior, other)
            self.assertGreater(int(detail.sum()), 20)
            self.assertTrue(np.all(band[detail]))
            self.assertLess(float(np.abs(np.asarray(prior)/255-truth).sum()), band.sum())
            self.assertGreater(float(np.abs(np.asarray(prior)/255-truth).sum()), 1)

    def test_dark_light_composites_and_signed_error(self):
        band = np.ones((1, 2), bool)
        truth = np.array([[.25, .75]])
        fg = np.full((1, 2, 3), 128.)
        metrics = matrix.score(fg, truth, fg, truth, band, band)
        self.assertTrue(all(value == 0 for value in metrics.values()))
        metrics = matrix.score(fg, 1-truth, fg, truth, band, band)
        self.assertEqual(metrics["miss"], .25)
        self.assertEqual(metrics["extra"], .25)
        self.assertEqual(metrics["alpha_mae"], .5)
        self.assertEqual(metrics["black_mae"], 64)
        self.assertEqual(metrics["gray_mae"], 0)
        self.assertEqual(metrics["white_mae"], 63.5)
        # The same alpha on a contaminated foreground must still fail.
        metrics = matrix.score(fg+50, truth, fg, truth, band, band)
        self.assertEqual(metrics["alpha_mae"], 0)
        self.assertTrue(matrix.exceeds_screen(metrics))

    def test_flagging_everything_cannot_hide_false_alarms(self):
        rows = [dict.fromkeys(matrix.METRICS, .0) | {"flagged": f, "failed": d}
                for f in (True, False) for d in (True, False)]
        result = matrix.summary(rows)
        self.assertEqual(result["cases"], 4)
        self.assertEqual(result["flag_rate"], .5)
        self.assertEqual(result["failed"], 2)
        self.assertEqual(result["failed_unflagged"], 1)
        self.assertEqual(result["flagged_within_screen"], 1)

    def test_report_counts_missing_review_evidence_as_unflagged(self):
        def fake(image, prior):
            report = {"projection_backend": "stub"}
            if next(iteration) % 2:
                report["review_reasons"] = ["low_contrast"]
            return (image, prior), report

        iteration = iter(range(36))
        with patch("batch_color.edge_detail.cutout_layers", side_effect=fake):
            report = matrix.run("development")
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["summary"]["flag_rate"], .5)
        self.assertFalse(report["cases"][0]["has_diagnostics"])
        self.assertEqual(report["by_background"]["near"]["cases"], 12)
        self.assertEqual(report["by_material"]["lace"]["cases"], 9)

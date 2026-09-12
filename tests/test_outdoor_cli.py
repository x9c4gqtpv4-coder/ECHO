import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.cli import main
from batch_color.outdoor import match_outdoor
from batch_color.safety import file_hash


class OutdoorCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.png"
        self.reference = self.root / "reference.png"
        self.evidence = self.root / "evidence.json"
        self.output = self.root / "results" / "candidate.png"
        Image.new("RGB", (48, 48), (90, 110, 130)).save(self.source)
        Image.new("RGB", (48, 48), (112, 130, 150)).save(self.reference)
        Image.new("L", (48, 48), 255).save(self.root / "domain.png")
        pixels = np.zeros((48, 48), dtype=np.uint8)
        pixels[12:36, 12:36] = 255
        Image.fromarray(pixels).save(self.root / "sample.png")
        self.config = {
            "schema_version": 1,
            "regions": [{"name": "background", "source_mask": "domain.png",
                         "reference_mask": "domain.png", "anchors": [
                             {"name": "same-material", "source_mask": "sample.png",
                              "reference_mask": "sample.png", "evidence": "user_paired_surface"}
                         ]}],
        }
        self.write_config()

    def write_config(self):
        self.evidence.write_text(json.dumps(self.config), encoding="utf-8")

    def run_cli(self, *options, output=None):
        args = ["outdoor-match", "--input", str(self.source), "--reference", str(self.reference),
                "--evidence", str(self.evidence), "--output", str(output or self.output), *options]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(args)

    def assert_no_artifacts(self):
        directory = self.output.parent
        self.assertFalse(directory.exists() and any(p.is_file() for p in directory.rglob("*")))

    def test_roundtrip_and_report_binds_every_input_and_output(self):
        preview = self.output.parent / "comparison.jpg"
        before = {path: file_hash(path) for path in self.root.glob("*") if path.is_file()}
        self.assertEqual(self.run_cli("--preview", str(preview)), 0)
        report_path = Path(str(self.output) + ".report.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["status"], "review")
        self.assertFalse(report["accepted"])
        self.assertFalse(report["approved_by_human"])
        self.assertEqual(report["publication"], "staged-validated-report-last")
        self.assertEqual(set(report["artifacts"]), {"candidate", "preview"})
        for row in report["artifacts"].values():
            self.assertEqual(file_hash(row["path"]), row["sha256"])
        self.assertEqual(report["export_verification"]["sha256"], file_hash(self.output))
        self.assertTrue(report["export_verification"]["lossless"])
        self.assertEqual(len(report["input_hashes"]), 5)
        for path, digest in before.items():
            self.assertEqual(file_hash(path), digest)
            self.assertEqual(report["input_hashes"][str(path.resolve())], digest)
        with Image.open(self.output) as candidate:
            self.assertEqual(candidate.size, (48, 48))
            self.assertEqual(candidate.mode, "RGB")
            self.assertTrue(candidate.info.get("icc_profile"))
            self.assertNotEqual(candidate.getpixel((20, 20)), (90, 110, 130))
        self.assertEqual(set(p.name for p in self.output.parent.iterdir()),
                         {"candidate.png", "candidate.png.report.json", "comparison.jpg"})

    def test_tiff_master_strict_exit_reports_review_not_execution_failure(self):
        destination = self.output.with_suffix(".tiff")
        self.assertEqual(self.run_cli("--strict-quality-exit", output=destination), 3)
        self.assertTrue(destination.is_file())
        report = json.loads(Path(str(destination) + ".report.json").read_text())
        self.assertEqual(report["quality_status"], "review")
        self.assertTrue(report["export_verification"]["lossless"])

    def test_refuses_overwriting_any_input_even_with_overwrite(self):
        for name in ("source.png", "reference.png", "domain.png", "sample.png", "evidence.json"):
            with self.subTest(name=name):
                path = self.root / name
                before = file_hash(path)
                self.assertEqual(self.run_cli("--overwrite", output=path), 2)
                self.assertEqual(file_hash(path), before)
                self.assertFalse(Path(str(path) + ".report.json").exists())
        # The report and preview destinations also belong to the protected write set.
        self.assertEqual(self.run_cli("--report", str(self.evidence), "--overwrite"), 2)
        self.assertEqual(self.run_cli("--preview", str(self.source), "--overwrite"), 2)
        self.assert_no_artifacts()

    def test_existing_artifacts_require_explicit_overwrite(self):
        self.assertEqual(self.run_cli(), 0)
        before = file_hash(self.output)
        self.assertEqual(self.run_cli("--strength", "0.4"), 2)
        self.assertEqual(file_hash(self.output), before)
        self.assertEqual(self.run_cli("--strength", "0.4", "--overwrite"), 0)
        self.assertNotEqual(file_hash(self.output), before)

    def test_rejects_invalid_json_without_publishing(self):
        malformed = [
            '{"schema_version":1,"schema_version":1,"regions":[]}',
            '{"schema_version":NaN,"regions":[]}',
            '{"schema_version":1e999,"regions":[]}',
            '{"schema_version":true,"regions":[]}',
            '{"schema_version":1,"regions":[],"automatic":true}',
            '{"schema_version":1,"regions":[]}',
            '[]', '{',
        ]
        for payload in malformed:
            with self.subTest(payload=payload):
                self.evidence.write_text(payload)
                self.assertEqual(self.run_cli(), 2)
                self.assert_no_artifacts()

    def test_rejects_unknown_nested_fields_and_unconfirmed_pairs(self):
        anchor = self.config["regions"][0]["anchors"][0]
        anchor["automatic_color"] = True
        self.write_config()
        self.assertEqual(self.run_cli(), 2)
        del anchor["automatic_color"]
        anchor["evidence"] = "automatic"
        self.write_config()
        self.assertEqual(self.run_cli(), 2)
        self.assert_no_artifacts()

    def test_missing_mask_produces_no_artifacts(self):
        self.config["regions"][0]["reference_mask"] = "missing.png"
        self.write_config()
        self.assertEqual(self.run_cli(), 2)
        self.assert_no_artifacts()

    def test_no_implicit_mask_mode_conversion_or_resize(self):
        for mode, size in (("RGB", (48, 48)), ("L", (47, 48)), ("I;16", (48, 48))):
            with self.subTest(mode=mode, size=size):
                Image.new(mode, size).save(self.root / "domain.png")
                self.assertEqual(self.run_cli(), 2)
                self.assert_no_artifacts()

    def test_protected_pixels_are_exactly_preserved_and_mask_is_hashed(self):
        path = self.root / "protection.png"
        pixels = np.zeros((48, 48), dtype=np.uint8)
        pixels[:, 42:] = 255
        Image.fromarray(pixels).save(path)
        self.assertEqual(self.run_cli("--protected-mask", str(path)), 0)
        with Image.open(self.output) as candidate, Image.open(self.source) as source:
            np.testing.assert_array_equal(np.asarray(candidate)[:, 42:], np.asarray(source)[:, 42:])
        report = json.loads(Path(str(self.output) + ".report.json").read_text())
        self.assertEqual(report["protected_pixels_changed"], 0)
        self.assertEqual(report["input_hashes"][str(path.resolve())], file_hash(path))

    def test_invalid_protected_mask_is_not_coerced(self):
        path = self.root / "protection.png"
        Image.new("RGB", (48, 48), "white").save(path)
        self.assertEqual(self.run_cli("--protected-mask", str(path)), 2)
        self.assert_no_artifacts()

    def test_nonfinite_strength_and_jpeg_master_are_rejected(self):
        for value in ("nan", "inf", "-1", "1.1"):
            self.assertEqual(self.run_cli("--strength", value), 2)
        self.assertEqual(self.run_cli(output=self.output.with_suffix(".jpg")), 2)
        self.assert_no_artifacts()

    def test_input_change_during_render_prevents_all_publication(self):
        def mutate(*args, **kwargs):
            result = match_outdoor(*args, **kwargs)
            Image.new("L", (48, 48), 254).save(self.root / "domain.png")
            return result
        with patch("batch_color.outdoor_cli.match_outdoor", side_effect=mutate):
            self.assertEqual(self.run_cli(), 2)
        self.assert_no_artifacts()

    def test_oversized_header_is_rejected_before_any_rgb_decode(self):
        with patch("batch_color.outdoor_cli._header_size", return_value=(8000, 5000)), \
                patch("batch_color.outdoor_cli.load_srgb") as decoder:
            self.assertEqual(self.run_cli(), 2)
            decoder.assert_not_called()
        self.assert_no_artifacts()

    def test_header_reader_does_not_decode_pixels_and_applies_orientation(self):
        from batch_color.outdoor_cli import _header_size
        with patch("batch_color.outdoor_cli.Image.open") as opener:
            opened = opener.return_value.__enter__.return_value
            opened.size = (100, 200)
            opened.getexif.return_value = {274: 6}
            self.assertEqual(_header_size(self.source), (200, 100))
            opened.load.assert_not_called()

    def test_extreme_aspect_preview_is_rejected_before_decode(self):
        with patch("batch_color.outdoor_cli._header_size", side_effect=[(48, 48), (4_000_000, 8)]), \
                patch("batch_color.outdoor_cli.load_srgb") as decoder:
            self.assertEqual(self.run_cli("--preview", str(self.output.parent / "preview.jpg")), 2)
            decoder.assert_not_called()
        self.assert_no_artifacts()


if __name__ == "__main__":
    unittest.main()

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.illumination_cli import register_parser, run_illumination_match
from batch_color.image_io_high_precision import load_high_precision
from batch_color.safety import file_hash


class IlluminationCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'source.png'
        self.target = self.root/'target.png'
        self.mask = self.root/'mask.png'
        self.evidence = self.root/'evidence.json'
        self.output = self.root/'result'/'candidate.png'
        Image.new('RGB', (24, 24), (150, 112, 88)).save(self.source)
        Image.new('RGB', (24, 24), (145, 112, 90)).save(self.target)
        Image.new('L', (24, 24), 255).save(self.mask)
        self.record = {
            'schema_version': 1, 'kind': 'uniform_skin',
            'color_space': 'linear_srgb', 'source_sha256': file_hash(self.source),
            'target_evidence': {'path': 'target.png', 'sha256': file_hash(self.target)},
            'source_rgb': [.3, .16, .09], 'target_rgb': [.28, .16, .095],
            'evidence': 'confirmed_same_subject_skin',
        }
        self.write_record()

    def write_record(self):
        self.evidence.write_text(json.dumps(self.record), encoding='utf-8')

    def run_cli(self, *extra):
        parser = argparse.ArgumentParser()
        register_parser(parser.add_subparsers(dest='command', required=True))
        args = parser.parse_args(['illumination-match', '--input', str(self.source),
                                 '--edit-mask', str(self.mask), '--evidence', str(self.evidence),
                                 '--output', str(self.output), *extra])
        with contextlib.redirect_stdout(io.StringIO()):
            return run_illumination_match(args)

    def test_uniform_skin_exports_verified_16bit_bound_report(self):
        self.assertEqual(self.run_cli(), 0)
        report = json.loads(Path(str(self.output)+'.report.json').read_text())
        self.assertFalse(report['accepted'])
        self.assertFalse(report['approved_by_human'])
        self.assertEqual(report['publication'], 'staged-validated-report-last')
        self.assertEqual(report['export_verification']['bit_depth'], 16)
        self.assertEqual(report['export_verification']['sha256'], file_hash(self.output))
        self.assertEqual(len(report['input_hashes']), 4)
        self.assertEqual(report['source_binding_verified'], True)
        self.assertEqual(report['target_evidence_binding_verified'], True)
        self.assertFalse(report['sample_values_recomputed_from_images'])
        for entry in report['artifacts'].values():
            self.assertEqual(file_hash(entry['path']), entry['sha256'])
        loaded = load_high_precision(self.output)
        self.assertEqual(loaded.metadata['original_bit_depth'], 16)
        self.assertGreater(np.max(np.abs(loaded.rgb-load_high_precision(self.source).rgb)), .001)

    def test_spatial_identity_and_protection(self):
        protected = self.root/'protect.png'
        Image.new('L', (24, 24), 255).save(protected)
        self.assertEqual(self.run_cli('--protected-mask', str(protected)), 0)
        np.testing.assert_array_equal(load_high_precision(self.output).rgb, load_high_precision(self.source).rgb)
        self.output = self.output.with_name('spatial.png')
        self.record = {k: v for k, v in self.record.items() if k not in {'source_rgb', 'target_rgb', 'evidence'}}
        self.record.update(kind='spatial', anchors=[
            {'x': x, 'y': y, 'source_rgb': [.3,.16,.09], 'target_rgb': [.3,.16,.09], 'evidence': 'user_paired_surface'}
            for x, y in [(0,0), (1,0), (0,1), (1,1)]])
        self.write_record()
        self.assertEqual(self.run_cli('--strict-quality-exit'), 3)
        np.testing.assert_array_equal(load_high_precision(self.output).rgb, load_high_precision(self.source).rgb)

    def test_source_and_target_binding_refused(self):
        for role in ('source', 'target'):
            with self.subTest(role=role):
                if role == 'source':
                    self.record['source_sha256'] = '0'*64
                else:
                    self.record['source_sha256'] = file_hash(self.source)
                    self.record['target_evidence']['sha256'] = '0'*64
                self.write_record()
                with self.assertRaises(ValueError):
                    self.run_cli()
                self.assertFalse(self.output.exists())

    def test_duplicate_nonfinite_unknown_and_missing_fields_rejected(self):
        records = ['{"schema_version":1,"schema_version":1}', '{"schema_version":NaN}', '{"schema_version":1e999}', '[]']
        for text in records:
            self.evidence.write_text(text)
            with self.assertRaises(ValueError):
                self.run_cli()
        self.record['automatic_approval'] = True
        self.write_record()
        with self.assertRaises(ValueError):
            self.run_cli()
        del self.record['automatic_approval']
        del self.record['target_evidence']
        self.write_record()
        with self.assertRaises(ValueError):
            self.run_cli()
        self.assertFalse(self.output.exists())

    def test_mask_size_mode_and_orientation_rejected(self):
        for mode, size in [('L',(12,12)), ('RGB',(24,24))]:
            Image.new(mode,size).save(self.mask)
            with self.assertRaises(ValueError):
                self.run_cli()
        self.assertFalse(self.output.exists())

    def test_output_collision_and_symlink_rejected(self):
        original = file_hash(self.source)
        self.output = self.source
        with self.assertRaises(ValueError):
            self.run_cli('--overwrite')
        self.assertEqual(file_hash(self.source), original)
        self.output = self.root/'alias.png'
        self.output.symlink_to(self.target)
        with self.assertRaises(ValueError):
            self.run_cli('--overwrite')

    def test_existing_output_not_overwritten_by_default(self):
        self.run_cli()
        old_hash = file_hash(self.output)
        with self.assertRaises(FileExistsError):
            self.run_cli()
        self.assertEqual(file_hash(self.output), old_hash)

    def test_input_mutation_refuses_publication_and_cleans_stage(self):
        from batch_color.illumination_cli import apply_illumination_field as original
        def change(*args, **kwargs):
            Image.new('RGB', (24,24), (120,110,90)).save(self.target)
            return original(*args, **kwargs)
        with patch('batch_color.illumination_cli.apply_illumination_field', side_effect=change):
            with self.assertRaises(RuntimeError):
                self.run_cli()
        self.assertFalse(self.output.exists())
        self.assertFalse(Path(str(self.output)+'.report.json').exists())
        self.assertFalse(any(self.output.parent.glob('.*')))


if __name__ == '__main__':
    unittest.main()

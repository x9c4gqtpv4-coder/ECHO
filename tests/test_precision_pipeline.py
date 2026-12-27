"""Integration contracts for the opt-in SKU candidate pipeline.

The perception adapter is deterministic; statistics, colour transformations,
16-bit encoding and publication are exercised with real implementations.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.image_io_high_precision import load_high_precision
from batch_color.perception_v2 import PerceptionResult
from batch_color.safety import file_hash


class PrecisionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # macOS /var itself is a system symlink; fixtures use the canonical root
        # so symlink rejection tests exercise the authored alias, not /var.
        self.root = Path(self.temp.name).resolve()
        self.dataset = self.root / 'dataset'
        self.sku = 'sku-test-01'
        self.source_dir = self.dataset / self.sku
        self.source_dir.mkdir(parents=True)
        self.output_root = self.root / 'output'
        self.run_name = 'integration-pilot'
        self.destination = self.output_root / self.run_name / self.sku
        self.reference = self.source_dir / '指定场景.png'
        self.actions = [self.source_dir / f'成品动作_{i}.png' for i in (1, 2)]
        for index, path in enumerate([self.reference, *self.actions]):
            self.write_image(path, index)
        self.initial_hashes = {path: file_hash(path) for path in [self.reference, *self.actions]}

    @staticmethod
    def write_image(path, variant=0):
        y, x = np.mgrid[:256, :256]
        pixels = np.zeros((256, 256, 3), np.float64)
        pixels[:] = [174, 156, 139]
        pixels[:, 64:192] = [92, 72, 91]
        pixels[32:112, 80:176] = [178, 126, 102]
        pixels += (x[..., None] / 255 + y[..., None] / 255) * 9
        pixels += np.array([variant * 3, -variant * 2, variant], float)
        Image.fromarray(np.rint(pixels).astype(np.uint8), 'RGB').save(path)

    @staticmethod
    def perception(image, image_path=None, **kwargs):
        h, w = image.height, image.width
        zero = np.zeros((h, w), np.float32)
        person = zero.copy()
        person[:, w // 4:3 * w // 4] = 1
        face = zero.copy()
        face[h // 8:7 * h // 16, 5 * w // 16:11 * w // 16] = 1
        garment = np.maximum(0, person - face)
        masks = {name: zero.copy() for name in (
            'body_skin', 'hair', 'accessories', 'protected_features',
            'unknown_person', 'neck', 'arms', 'hands')}
        masks.update(person=person, background=1 - person, face_skin=face,
                     skin=face.copy(), garment=garment)
        for name, left, right in [('forehead', 80, 176), ('left_cheek', 80, 128),
                                  ('right_cheek', 128, 176)]:
            m = zero.copy()
            m[40:88, left:right] = 1
            masks[name] = m
        return PerceptionResult(masks, {
            'schema': 'echo.perception.v2', 'accepted': False,
            'quality_status': 'review', 'width': w, 'height': h,
            'proxy_size': [w, h], 'warnings': [],
            'identity': {'person_backend': 'deterministic_test_fixture',
                         'semantic_backend': 'deterministic_test_fixture'},
            'parts': {name: {'status': 'measurable_candidate',
                             'core_pixels': int(np.count_nonzero(mask)),
                             'review_required': True}
                      for name, mask in masks.items()},
            'edge_refinement': {'method': 'test_supplied_exact_coverage',
                                'physical_alpha_verified': False,
                                'known_pixels_changed': 0},
        })

    def run_pipeline(self, **changes):
        from batch_color.precision_pipeline import run_precision_sku
        kwargs = dict(dataset_root=self.dataset, sku=self.sku,
                      output_root=self.output_root, run_name=self.run_name,
                      analysis_edge=256)
        kwargs.update(changes)
        with patch('batch_color.precision_pipeline.analyze_regions',
                   side_effect=self.perception):
            return run_precision_sku(**kwargs)

    def assert_inputs_unchanged(self):
        for path, digest in self.initial_hashes.items():
            self.assertEqual(file_hash(path), digest, str(path))

    def assert_no_publication(self):
        self.assertFalse(self.destination.exists())
        if self.output_root.exists():
            self.assertFalse(any(path.is_file() for path in self.output_root.rglob('*')))

    def test_missing_reference_or_action_refuses_publication(self):
        saved = self.reference.read_bytes()
        self.reference.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.run_pipeline()
        self.assert_no_publication()
        self.reference.write_bytes(saved)
        for action in self.actions:
            action.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.run_pipeline()
        self.assert_no_publication()

    def test_duplicate_reference_refuses_publication(self):
        self.write_image(self.source_dir / '指定场景.jpg')
        with self.assertRaises(ValueError):
            self.run_pipeline()
        self.assert_no_publication()
        self.assert_inputs_unchanged()

    def test_sku_and_run_name_must_be_single_safe_components(self):
        for field in ('sku', 'run_name'):
            for value in ('', '.', '..', '../outside', 'nested/sku',
                          'nested\\sku', str(self.root / 'outside')):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        self.run_pipeline(**{field: value})
        self.assert_no_publication()
        self.assert_inputs_unchanged()

    def test_symlinked_sku_and_source_are_refused(self):
        alias = self.dataset / 'alias-sku'
        alias.symlink_to(self.source_dir, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.run_pipeline(sku=alias.name)
        first = self.actions[0]
        original = first.read_bytes()
        first.unlink()
        first.symlink_to(self.actions[1])
        with self.assertRaises(ValueError):
            self.run_pipeline()
        self.assert_no_publication()
        first.unlink()
        first.write_bytes(original)
        self.assert_inputs_unchanged()

    def test_same_stem_output_collision_refuses_publication(self):
        self.write_image(self.source_dir / '成品动作_1.jpg')
        with self.assertRaises(ValueError):
            self.run_pipeline()
        self.assert_no_publication()
        self.assert_inputs_unchanged()

    def test_existing_destination_is_never_replaced(self):
        self.destination.mkdir(parents=True)
        marker = self.destination / 'do-not-overwrite.txt'
        marker.write_text('existing delivery', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.run_pipeline()
        self.assertEqual(marker.read_text(), 'existing delivery')
        self.assertEqual(list(self.destination.iterdir()), [marker])
        self.assert_inputs_unchanged()

    def test_input_change_during_render_blocks_whole_sku_publication(self):
        from batch_color.precision_pipeline import render_base as original
        changed = False

        def mutate(*args, **kwargs):
            nonlocal changed
            rendered = original(*args, **kwargs)
            if not changed:
                self.write_image(self.reference, 7)
                changed = True
            return rendered

        with patch('batch_color.precision_pipeline.render_base', side_effect=mutate):
            with self.assertRaises(RuntimeError):
                self.run_pipeline()
        self.assertTrue(changed)
        self.assert_no_publication()
        for action in self.actions:
            self.assertEqual(file_hash(action), self.initial_hashes[action])

    def test_complete_sku_exports_bound_16bit_candidates_and_observe_is_exact_base(self):
        from batch_color import precision_pipeline as engine
        # Invalid, unrelated products prove the scan only consumes named inputs.
        (self.source_dir / '服装产品.png').write_bytes(b'not an image')
        (self.source_dir / '其他图片.jpg').write_bytes(b'not an image')
        with (patch.object(engine,'render_base',wraps=engine.render_base) as render,
              patch.object(engine,'save_high_precision',wraps=engine.save_high_precision) as save,
              patch.object(engine,'_verify_inputs',wraps=engine._verify_inputs) as verify,
              patch.object(engine,'choose_anchor',return_value=(1,[]))):
            summary = self.run_pipeline()
        self.assertEqual(render.call_count,len(self.actions))
        self.assertEqual(save.call_count,len(self.actions))
        checks=[set(call.args[0]) for call in verify.call_args_list]
        self.assertEqual(checks[-1],{str(p) for p in self.initial_hashes})
        self.assertTrue(all(len(batch)<len(self.initial_hashes) for batch in checks[:-1]))
        self.assertEqual(summary['skin_anchor'],self.actions[1].name)
        self.assertEqual([item['input'] for item in summary['items']],[str(p) for p in self.actions])
        self.assertEqual(summary['count'], 2)
        self.assertEqual(summary['skin_policy'], 'observe')
        self.assertEqual(summary['skin_residual_applied_count'], 0)
        self.assertFalse(summary['accepted'])
        self.assertTrue(summary['human_review_required'])
        self.assertTrue(summary['input_hashes_unchanged'])
        self.assertEqual(Path(summary['output_directory']), self.destination)
        self.assertEqual(len(list((self.destination / 'candidates').glob('*.png'))), 2)
        stored = json.loads((self.destination / 'summary.json').read_text())
        self.assertEqual(stored, summary)
        for relative, digest in summary['artifact_hashes'].items():
            artifact = self.destination / relative
            self.assertTrue(artifact.is_file(), relative)
            self.assertTrue(artifact.is_relative_to(self.destination))
            self.assertEqual(file_hash(artifact), digest, relative)
        for action in self.actions:
            report = json.loads((self.destination / 'reports' / (action.stem + '.json')).read_text())
            self.assertEqual(report['input'], str(action))
            self.assertEqual(report['input_sha256'], self.initial_hashes[action])
            self.assertFalse(report['accepted'])
            self.assertFalse(report['base_is_frozen_a0_output'])
            output = self.destination / report['output']
            self.assertEqual(report['export_verification']['sha256'], file_hash(output))
            self.assertEqual(report['export_verification']['bit_depth'], 16)
            candidate = load_high_precision(output)
            base_path = self.destination / 'base_comparison' / (action.stem + '.png')
            self.assertFalse(base_path.samefile(output))
            self.assertEqual(file_hash(output),file_hash(base_path))
            self.assertEqual(report['base_export_verification']['verification'],'sha256_match_to_reopened_candidate')
            base = load_high_precision(base_path)
            self.assertEqual(candidate.rgb.shape, (256, 256, 3))
            self.assertEqual(candidate.metadata['original_bit_depth'], 16)
            np.testing.assert_array_equal(candidate.rgb, base.rgb)
            np.testing.assert_array_equal(report['skin_plan']['delta_ab'], [0., 0.])
            self.assertFalse(report['skin_render']['applied'])
            self.assertEqual(report['native_protection']['protected_residual_changed_pixels'], 0)
            self.assertEqual(report['native_protection']['outside_skin_residual_changed_pixels'], 0)
            self.assertGreater(np.max(np.abs(candidate.rgb - load_high_precision(action).rgb)), .0001)
        self.assert_inputs_unchanged()

    def test_changed_skin_residual_retains_distinct_verified_base(self):
        summary=self.run_pipeline(skin_policy='same_sku_candidate')
        self.assertEqual(summary['skin_residual_applied_count'],1)
        item=next(i for i in summary['items'] if i['skin_residual_applied'])
        name=Path(item['input']).stem
        report=json.loads((self.destination/'reports'/f'{name}.json').read_text())
        self.assertTrue(report['base_export_verification']['reopened'])
        candidate=load_high_precision(self.destination/item['output'])
        base=load_high_precision(self.destination/report['base_export_verification']['path'])
        self.assertFalse(np.array_equal(candidate.rgb,base.rgb))

    def test_corrupt_verified_copy_blocks_publication(self):
        def truncate(src,dst,**kwargs):
            dst.write(src.read(10))
        with patch('batch_color.precision_pipeline.shutil.copyfileobj',side_effect=truncate):
            with self.assertRaisesRegex(RuntimeError,'copy failed verification'):
                self.run_pipeline()
        self.assert_no_publication()
        self.assert_inputs_unchanged()

    def test_second_candidate_failure_publishes_nothing_from_the_sku(self):
        from batch_color.precision_pipeline import save_high_precision as original

        def fail_second(rgb, path, **kwargs):
            if Path(path).name == '成品动作_2.png' and Path(path).parent.name == 'candidates':
                raise OSError('simulated second candidate write failure')
            return original(rgb, path, **kwargs)

        with patch('batch_color.precision_pipeline.save_high_precision', side_effect=fail_second):
            with self.assertRaisesRegex(OSError, 'second candidate'):
                self.run_pipeline()
        self.assert_no_publication()
        self.assert_inputs_unchanged()

    def test_dotdot_root_cannot_bypass_source_output_separation(self):
        traversed = self.root / 'traversed'
        traversed.mkdir()
        alternate_dataset = traversed / '..' / 'dataset'
        with self.assertRaises(ValueError):
            self.run_pipeline(dataset_root=alternate_dataset,
                              output_root=self.source_dir, run_name='nested')
        self.assertFalse((self.source_dir / 'nested').exists())
        self.assert_inputs_unchanged()

    def test_destination_created_at_publish_is_not_replaced(self):
        from batch_color.precision_pipeline import _publish_directory as original_publish
        raced = False

        def race(path, target):
            nonlocal raced
            if Path(target) == self.destination:
                self.destination.mkdir(parents=True)
                raced = True
            return original_publish(path, target)

        with patch('batch_color.precision_pipeline._publish_directory', side_effect=race):
            with self.assertRaises(FileExistsError):
                self.run_pipeline()
        self.assertTrue(raced)
        self.assertTrue(self.destination.is_dir())
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assert_inputs_unchanged()

    def test_identity_failure_leaves_no_staging_directory(self):
        with patch('batch_color.precision_pipeline.runtime_identity',
                   side_effect=RuntimeError('identity unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'identity unavailable'):
                self.run_pipeline()
        self.assert_no_publication()
        if self.output_root.exists():
            self.assertFalse(any(p.name.startswith('.') for p in self.output_root.rglob('*')))
        self.assert_inputs_unchanged()


if __name__ == '__main__':
    unittest.main()

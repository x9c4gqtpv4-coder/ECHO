import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from batch_color import workflow
from batch_color.safety import atomic_json, file_hash
import test_workflow as fixtures
import test_sku_pipeline as sku_fixtures
from batch_color.sku_pipeline import run_sku_pilot, run_sku_simple_pilot
from scripts.export_source import is_source_path
from scripts import export_source as exporter
from scripts.build_release import NATIVE_FILES


class DeliveryIntegrityTests(unittest.TestCase):
    def _package(self, root):
        return fixtures.ReviewWorkflowTests._package(root)

    def _approve(self, root):
        return workflow.review_sku_output(root, decision='approve', reviewer='test', reason='isolated fixture')

    def test_extra_candidates_and_notes_never_enter_approval(self):
        for filename in ('extra.png', 'notes.txt'):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as d:
                root, out = self._package(Path(d))
                if filename.endswith('.png'):
                    Image.new('RGB', (24, 24), 'blue').save(out.parent / filename)
                else:
                    (out.parent / filename).write_text('unexpected')
                with self.assertRaises((ValueError, RuntimeError)):
                    self._approve(root)
                self.assertFalse((root / workflow.APPROVED_DIRECTORY).exists())

    def test_replaced_mask_is_not_current_generation_evidence(self):
        for damaged in (False, True):
            with self.subTest(damaged=damaged), tempfile.TemporaryDirectory() as d:
                root, _ = self._package(Path(d))
                m = root / '蒙版/person.png'
                if damaged:
                    m.write_bytes(b'not an image')
                else:
                    Image.new('L', (24, 24), 0).save(m)
                with self.assertRaises((ValueError, RuntimeError)):
                    self._approve(root)
                self.assertFalse((root / workflow.APPROVED_DIRECTORY).exists())

    def test_legacy_without_mask_seal_cannot_be_auto_upgraded_at_review(self):
        with tempfile.TemporaryDirectory() as d:
            root, _ = self._package(Path(d))
            s = json.loads((root / 'summary.json').read_text())
            s.pop('artifact_seal', None)
            atomic_json(root / 'summary.json', s)
            with self.assertRaisesRegex((ValueError, RuntimeError), 'seal|regenerate'):
                self._approve(root)
            _, rec = workflow.review_sku_output(root, decision='reject', reviewer='test', reason='historic review only')
            self.assertFalse(rec['accepted'])

    def test_candidate_alias_is_refused_even_when_hash_matches(self):
        with tempfile.TemporaryDirectory() as d:
            root, out = self._package(Path(d))
            real = root / 'real.png'
            out.rename(real)
            out.symlink_to(real)
            with self.assertRaises((ValueError, RuntimeError)):
                self._approve(root)

    def test_unrecorded_mask_and_linked_review_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root, _ = self._package(base)
            Image.new('L', (24, 24), 0).save(root / '蒙版/extra.png')
            with self.assertRaises(RuntimeError):
                self._approve(root)
        for sidecar in ('summary.json', '审核记录', '已批准成品', 'review-status.json'):
            with self.subTest(sidecar=sidecar), tempfile.TemporaryDirectory() as d:
                base = Path(d)
                root, _ = self._package(base)
                p = root / sidecar
                real = base / 'external'
                if p.exists():
                    p.rename(real)
                else:
                    real.mkdir()
                p.symlink_to(real)
                with self.assertRaises(ValueError):
                    self._approve(root)

    def test_added_candidate_or_mask_during_copy_rolls_back(self):
        for extra in ('candidate', 'mask'):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as d:
                root, out = self._package(Path(d))
                original = workflow.shutil.copy2
                def racing_copy(source, target, *args, **kwargs):
                    r = original(source, target, *args, **kwargs)
                    if extra == 'candidate':
                        Image.new('RGB', (24, 24), 'green').save(out.parent / 'extra.png')
                    else:
                        Image.new('L', (24, 24), 0).save(root / '蒙版/extra.png')
                    return r
                with patch('batch_color.workflow.shutil.copy2', racing_copy):
                    with self.assertRaises(RuntimeError):
                        self._approve(root)
                self.assertFalse((root / workflow.APPROVED_DIRECTORY).exists())
                self.assertEqual(json.loads((root / 'review-status.json').read_text())['status'], 'candidate')

    def test_generation_cannot_reseal_and_corrupt_mask_does_not_seal(self):
        with tempfile.TemporaryDirectory() as d:
            root, _ = self._package(Path(d))
            with self.assertRaises(ValueError):
                workflow.seal_sku_output(root)
            summary = json.loads((root / 'summary.json').read_text())
            summary.pop('artifact_seal')
            atomic_json(root / 'summary.json', summary)
            (root / '蒙版/person.png').write_bytes(b'broken')
            with self.assertRaises(ValueError):
                workflow.seal_sku_output(root)

    def test_canonical_target_names_cannot_share_mask_directory(self):
        for paths in [('成品动作1.png', '成品动作1.jpg'), ('成品动作A.png', '成品动作a.jpg'), ('成品动作é.png', '成品动作e\u0301.jpg')]:
            with self.subTest(paths=paths):
                with self.assertRaises(ValueError):
                    workflow.validate_target_names(paths)

    def test_direct_legacy_pipeline_does_not_publish_colliding_masks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sku = root / 'dataset/G'
            sku.mkdir(parents=True)
            for name in ('指定场景.png', '成品动作1.png', '成品动作1.jpg'):
                Image.new('RGB', (64, 80), (150, 130, 120)).save(sku / name)
            hashes = {p.name: file_hash(p) for p in sku.iterdir()}
            with patch('batch_color.sku_pipeline._two_region_masks', side_effect=sku_fixtures.SKUOutputContractTests._masks):
                with self.assertRaisesRegex(ValueError, 'collide'):
                    run_sku_simple_pilot(dataset_root=root / 'dataset', sku='G', output_root=root / 'out', run_name='collision')
            self.assertFalse((root / 'out/G').exists())
            self.assertEqual({p.name: file_hash(p) for p in sku.iterdir()}, hashes)
            self.assertFalse(list((root / 'out').glob('.*processing*')))

    def test_new_legacy_generation_binds_masks_before_publication(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sku = root / 'dataset/G'
            sku.mkdir(parents=True)
            for name in ('指定场景.png', '成品动作1.png'):
                Image.new('RGB', (64, 80), (150, 130, 120)).save(sku / name)
            with patch('batch_color.sku_pipeline._two_region_masks', side_effect=sku_fixtures.SKUOutputContractTests._masks):
                final, _ = run_sku_simple_pilot(dataset_root=root / 'dataset', sku='G', output_root=root / 'out', run_name='valid')
            summary = json.loads((final / 'summary.json').read_text())
            self.assertEqual(summary['artifact_seal']['masks'], {p.relative_to(final).as_posix(): file_hash(p) for p in (final / '蒙版').rglob('*.png')})
            self.assertTrue(self._approve(final)[1]['accepted'])

    def test_semantic_legacy_preflight_rejects_name_collision_before_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sku = root / 'dataset/G'
            sku.mkdir(parents=True)
            for name in ('指定场景.png', '成品动作1.png', '成品动作1.jpg'):
                Image.new('RGB', (64, 80), (150, 130, 120)).save(sku / name)
            with patch('batch_color.sku_pipeline.build_semantic_masks') as infer:
                with self.assertRaisesRegex(ValueError, 'collide'):
                    run_sku_pilot(dataset_root=root / 'dataset', sku='G', output_root=root / 'out', run_name='collision', garment_kind='set', garment_hint='any')
                infer.assert_not_called()
            self.assertFalse((root / 'out').exists())

    def test_export_has_no_private_work_and_includes_native_sources(self):
        for path in ('scripts/repair_product_truth_edges.py', 'scripts/build_photoshop.py', 'scripts/verify_photoshop_photo.py', 'src/batch_color/photoshop/server.py', 'tests/test_photoshop.py', 'docs/UPGRADE_PLAN_SKIN_PRECISION_20261101.md'):
            self.assertFalse(is_source_path(path), path)
        for path in ('tools/fast_render.c', 'tools/fast_edge.c', 'tools/vision_alpha.swift', 'Start-ECHO.command', 'desktop/mac_console.py', 'comfyui_echo/nodes.py'):
            self.assertTrue(is_source_path(path), path)

    def test_source_export_is_tracked_plus_explicit_additions_only(self):
        names = {
            'LICENSE', 'README.md', 'pyproject.toml', 'src/batch_color/transfer.py',
            'src/batch_color/sku_pipeline.py', 'src/batch_color/fast_batch.py',
            'src/batch_color/foreground.py', 'src/batch_color/edge_detail.py',
            'Start-ECHO.command', 'desktop/mac_console.py',
            'tools/person_mask/main.swift', 'tools/face_mask/main.swift', 'tools/pose_evidence/main.swift',
            'docs/UPGRADE_REPORT_0.4.2_2026-08-31.md',
            'docs/UPGRADE_REPORT_0.5.1_VALIDATION_READINESS.md',
            'docs/UPGRADE_REPORT_0.5.2_C1_OBSERVER.md',
            'docs/UPGRADE_REPORT_0.5.3_SAFETY_PLANNER.md',
            *NATIVE_FILES,
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'root'
            for n in names | {'scripts/private_unknown.py', 'scripts/repair_product_truth_edges.py'}:
                f = root / n
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text('fixture\n')
            (root / 'pyproject.toml').write_text('[project]\nversion="0.12.0"\n')
            tracked = names - {'src/batch_color/fast_batch.py'}
            tracked.add('scripts/repair_product_truth_edges.py')
            commands = []
            def git(command, **kwargs):
                commands.append(command)
                if 'ls-files' in command:
                    return b'\0'.join(n.encode() for n in tracked) + b'\0'
                return 'fixture-head' if kwargs.get('text') else b''
            with patch.object(exporter.subprocess, 'check_output', git):
                destination = Path(d) / 'share'
                exporter.export_source(root, destination)
            selected = {r['path'] for r in json.loads((destination / 'MANIFEST.json').read_text())['source_files']}
            self.assertIn('src/batch_color/fast_batch.py', selected)
            self.assertNotIn('scripts/private_unknown.py', selected)
            self.assertNotIn('scripts/repair_product_truth_edges.py', selected)
            self.assertTrue(NATIVE_FILES.issubset(selected))
            self.assertTrue(all('--others' not in args for args in commands))
            (root / 'src/batch_color/transfer.py').write_text(str(Path.home()) + '/private-client')
            with patch.object(exporter.subprocess, 'check_output', git):
                with self.assertRaisesRegex(ValueError, 'private paths'):
                    exporter.export_source(root, Path(d) / 'refuse')
            self.assertFalse((Path(d) / 'refuse').exists())

    def test_source_export_script_runs_without_pythonpath(self):
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        result = subprocess.run([sys.executable, str(Path(exporter.__file__)), '--help'],
                                env=env, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))


if __name__ == '__main__':
    unittest.main()

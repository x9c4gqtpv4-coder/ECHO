import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from batch_color import fast_batch, foreground
from batch_color.cli import main
from batch_color.runtime import _git_identity
from batch_color.safety import file_hash


class FastBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.src = self.root / 'A'
        self.src.mkdir()
        self.out = self.root / 'output'
        self.ref = self.src / '指定场景.png'
        self.paths = [self.src / f'成品动作{i}.png' for i in range(1, 3)]
        self.mask = Image.new('L', (128, 160), 0)
        ImageDraw.Draw(self.mask).rectangle((38, 0, 91, 159), fill=255)
        for i,p in enumerate([self.ref, *self.paths]):
            image = Image.new('RGB', self.mask.size, (170+12*i, 151+13*i, 153+9*i))
            image.paste((60+4*i, 24, 31), mask=self.mask)
            image.save(p)
        self.inputs = {p: file_hash(p) for p in self.src.iterdir()}
        self.args = ['sku-pilot', '--dataset-root', str(self.root), '--sku', 'A',
                     '--output-root', str(self.out), '--run-name', 't', '--fast']

    def test_real_cli_reuses_reference_and_publishes_only_candidates(self):
        with patch.object(fast_batch, 'person_proposal', return_value=(self.mask, 'injected')) as calls:
            self.assertEqual(main(self.args + ['--strict-quality-exit']), 3)
            self.assertCountEqual([c.args[1] for c in calls.call_args_list], [self.ref,*self.paths])
            self.assertEqual(main(self.args), 2)
        out = self.out/'A'
        report = json.loads((out/'summary.json').read_text())
        self.assertFalse(report['accepted'])
        self.assertTrue(report['shared_person_target'])
        self.assertEqual(report['status'], 'review')
        self.assertIn(report['anchor'], [p.name for p in self.paths])
        self.assertEqual(self.inputs, {p: file_hash(p) for p in self.src.iterdir()})
        self.assertTrue((out/'整套对照.jpg').is_file())
        for p in self.paths:
            target = out/'待复核候选'/p.name
            row = report['images'][p.name]
            self.assertLess(row['background_after'], row['background_before'])
            self.assertEqual(file_hash(target), row['output_sha256'])
            with Image.open(target) as image:
                self.assertEqual(image.size, self.mask.size)
                self.assertTrue(image.info['icc_profile'])
        self.assertNotIn(str(self.root), json.dumps(report,ensure_ascii=False))

    def test_garment_check_is_read_only_and_requires_all_masks(self):
        folder = self.root / 'check'
        (folder/'蒙版').mkdir(parents=True)
        Image.new('RGB',self.mask.size,(130,181,45)).save(folder/'标准.png')
        self.mask.save(folder/'蒙版/标准.png')
        option = ['--garment-check', str(folder)]
        with patch.object(fast_batch, 'person_proposal', return_value=(self.mask, 'auto')):
            self.assertEqual(main(self.args + option), 2)
            self.assertFalse((self.out/'A').exists())
            self.mask.save(folder/'蒙版'/self.paths[0].name)
            Image.new('L',self.mask.size).save(folder/'蒙版'/self.paths[1].name)
            self.assertEqual(main(self.args + option), 0)
            plain, _ = fast_batch.run_fast_batch(self.paths, self.ref, self.root/'plain', shared=True)
        report = json.loads((self.out/'A/summary.json').read_text())
        self.assertFalse(report['garment_color_verified'])
        checks = [report['images'][p.name]['garment_check'] for p in self.paths]
        self.assertGreater(checks[0]['after']['delta_e00_median'], 20)
        self.assertEqual(checks[1]['after']['status'], 'not_measurable')
        self.assertIsNone(checks[1]['after']['delta_e00_median'])
        for p in self.paths:
            with Image.open(self.out/'A/待复核候选'/p.name) as checked, Image.open(plain/'待复核候选'/p.name) as expected:
                np.testing.assert_array_equal(checked, expected)

    def test_supplied_mask_and_background_only_are_exact(self):
        matte = np.array(self.mask)
        matte[5,4] = 49
        m = self.root / 'mask.png'
        Image.fromarray(255-matte).save(m)
        with patch.object(fast_batch, 'person_proposal', side_effect=AssertionError):
            out, _ = fast_batch.run_fast_batch(self.paths, self.ref, self.out, person_strength=0,
                background_masks={p:m for p in self.inputs})
        for p in self.paths:
            with Image.open(out/'蒙版'/p.stem/'person.png') as saved:
                np.testing.assert_array_equal(saved, matte)
            with Image.open(p) as source, Image.open(out/'待复核候选'/p.name) as result:
                inside = (matte == 255)
                np.testing.assert_array_equal(np.array(source)[inside], np.array(result)[inside])

    def test_cutout_keeps_opaque_pixels_and_removes_hidden_backdrop(self):
        with patch.object(fast_batch, 'person_proposal', return_value=(self.mask, 'injected')):
            out, report = fast_batch.run_fast_batch(self.paths, None, self.out, cutout=True)
        self.assertEqual(report['count'], 2)
        for p in self.paths:
            with Image.open(out/'透明抠图'/p.name) as image, Image.open(p) as source, \
                    Image.open(out/'蒙版'/p.stem/'person.png') as alpha:
                self.assertEqual(image.mode, 'RGBA')
                np.testing.assert_array_equal(image.getchannel('A'), alpha)
                rgb, coverage = np.array(image.convert('RGB')), np.array(alpha)
                np.testing.assert_array_equal(rgb[coverage == 255], np.array(source)[coverage == 255])
                self.assertFalse(np.any(rgb[coverage == 0]))

    def test_changed_input_withdraws_the_group(self):
        def mutate(image, path, *, diagnostics=None):
            if path == self.ref:
                Image.new('RGB',image.size,'red').save(path)
            return self.mask, 'injected'
        with patch.object(fast_batch, 'person_proposal', side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                fast_batch.run_fast_batch(self.paths, self.ref, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob('.echo-*')))

    def test_background_only_refuses_empty_automatic_subject(self):
        empty = Image.new('L', self.mask.size, 11)
        with patch.object(fast_batch, 'person_proposal', return_value=(empty, 'auto')), \
                patch.object(fast_batch, 'maybe_object_proposal', return_value=None):
            with self.assertRaisesRegex(ValueError, '无法保护主体'):
                fast_batch.run_fast_batch(self.paths, self.ref, self.out, person_strength=0)
        self.assertFalse(self.out.exists())

    def test_empty_scene_is_valid_and_one_photo_has_no_pairwise_grade(self):
        def detect(image, path, *, diagnostics=None):
            return (Image.new('L', image.size) if path == self.ref else self.mask), 'auto'
        with patch.object(fast_batch, 'person_proposal', side_effect=detect):
            _, report = fast_batch.run_fast_batch(self.paths[:1], self.ref, self.out, shared=True)
        self.assertIsNone(report['within_person_tolerance'])
        self.assertFalse(report['accepted'])
        self.assertFalse(report['reference_mask']['review_reasons'])

    def test_partial_recovery_warning_reaches_summary(self):
        def detect(image, path, *, diagnostics=None):
            if path == self.paths[0]:
                diagnostics.update(secondary_inference=True, review_reasons=['suspected_filled_gap'])
            return self.mask, 'fake'
        with patch.object(fast_batch, 'person_proposal', side_effect=detect):
            _, report = fast_batch.run_fast_batch(self.paths, self.ref, self.out, shared=True)
        self.assertIn('suspected_filled_gap', report['edge_review'][self.paths[0].name])
        self.assertTrue(report['images'][self.paths[0].name]['secondary_inference'])
        self.assertFalse(report['accepted'])

    def test_negligible_automatic_person_never_authorizes_sku(self):
        weak = Image.new('L', self.mask.size, 0)
        ImageDraw.Draw(weak).rectangle((5, 6, 9, 10), fill=255)
        with patch.object(fast_batch, 'person_proposal', return_value=(weak, 'auto')):
            with self.assertRaisesRegex(ValueError, '无法保护主体'):
                fast_batch.run_fast_batch(self.paths, self.ref, self.out, shared=True)
        self.assertFalse(self.out.exists())

    def test_contact_sheets_are_bounded_and_ordered(self):
        paths = self.paths + [self.src / f'p{i}.png' for i in range(29)]
        for path in paths[2:]:
            path.write_bytes(self.paths[0].read_bytes())
        with patch.object(fast_batch, 'person_proposal', return_value=(self.mask, 'auto')):
            out, report = fast_batch.run_fast_batch(paths, self.ref, self.out)
        self.assertEqual(report['count'], 31)
        self.assertEqual(sorted(p.name for p in out.glob('*.jpg')), ['整套对照-001.jpg', '整套对照-002.jpg'])
        with Image.open(out / '整套对照-002.jpg') as page:
            self.assertEqual(page.height, 372)

    def test_no_subject_no_cutout(self):
        with patch.object(fast_batch, 'person_proposal', return_value=(Image.new('L', self.mask.size), 'empty')), \
                patch.object(fast_batch, 'maybe_object_proposal', return_value=None):
            with self.assertRaises(ValueError):
                fast_batch.run_fast_batch(self.paths, None, self.out, cutout=True)
        self.assertFalse(self.out.exists())

    def test_a_few_false_positive_pixels_cannot_authorize_whole_frame_edits(self):
        speck = Image.new('L', self.mask.size, 8)
        ImageDraw.Draw(speck).rectangle((48, 70, 50, 73), fill=255)
        with patch.object(fast_batch, 'person_proposal', return_value=(speck, 'auto')):
            for mode in (False, True):
                with self.assertRaisesRegex(ValueError, '无法保护主体'):
                    fast_batch.run_fast_batch(self.paths, None if mode else self.ref,
                                              self.out, person_strength=0, cutout=mode)
                self.assertFalse(self.out.exists())

    def test_loose_batches_never_spill_or_decode_twice(self):
        with patch.object(fast_batch, 'person_proposal', return_value=(self.mask, 'auto')), \
                patch.object(fast_batch, 'load_srgb', wraps=fast_batch.load_srgb) as decode, \
                patch.object(fast_batch, 'load_mask', side_effect=AssertionError), \
                patch.object(fast_batch, '_check', return_value=100_000_000):
            _, report = fast_batch.run_fast_batch(self.paths, self.ref, self.out)
            self.assertCountEqual([c.args[0] for c in decode.call_args_list], [self.ref, *self.paths])
            self.assertFalse(report['shared_person_target'])

    def test_only_weak_automatic_sources_get_object_rescue(self):
        weak = Image.new('L', self.mask.size, 9)
        with patch.object(fast_batch, 'person_proposal', return_value=(weak, 'auto')), \
                patch.object(fast_batch, 'maybe_object_proposal', return_value=(self.mask, 'vision_object')) as rescue:
            _, report = fast_batch.run_fast_batch(self.paths, self.ref, self.out, person_strength=0)
            self.assertEqual(rescue.call_count, len(self.paths))
            for p in self.paths:
                self.assertEqual(report['images'][p.name]['backend'], 'vision_object')
            self.assertEqual(report['reference_mask']['backend'], 'auto')

    def test_refuse_unsupported_requests_before_writing(self):
        for options in (['--replace-output'], ['--mask-backend','heuristic'], ['--pipeline-mode','semantic'],
                        ['--garment-anchor','x'], ['--person-strength','nan'], ['--mask-quality','fast']):
            self.assertEqual(main(self.args + options), 2)
        with self.assertRaises(ValueError):
            fast_batch.run_fast_batch(self.paths*2, self.ref, self.out)
        with self.assertRaises(ValueError):
            fast_batch.run_fast_batch(self.paths, self.ref, self.src/'nested', shared=True)
        self.assertFalse(self.out.exists())

    def test_high_precision_input_never_silently_converted(self):
        p = self.src / '16.png'
        Image.fromarray(np.full((64,64),2000,np.uint16)).save(p)
        with self.assertRaisesRegex(ValueError,'High-bit-depth'):
            fast_batch.run_fast_batch([p],None,self.out,cutout=True)
        self.assertFalse(self.out.exists())

    def test_helper_fallback_preserves_odd_geometry_and_handles_vision_error(self):
        image = Image.new('RGB',(1601,67))
        def fallback(path, *, canonical_image):
            self.assertEqual(canonical_image.size, (801,34))
            return Image.new('L', canonical_image.size,193)
        for fn in (None, lambda *args: 3):
            with patch.object(foreground,'vision_kernel',return_value=fn):
                mask,backend = foreground.person_proposal(image, self.paths[0],fallback=fallback)
                self.assertEqual(mask.size,image.size)
                self.assertEqual(mask.getextrema(), (193,193))
                self.assertEqual(backend,'vision_helper')

    def test_native_vision_requests_do_not_overlap(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Lock
        from time import sleep
        active = Lock()
        def detector(*args):
            self.assertTrue(active.acquire(False), 'concurrent Vision call')
            sleep(.005)
            active.release()
            return 0
        image = Image.new('RGB', (71,83))
        with patch.object(foreground, 'vision_kernel', return_value=detector):
            with ThreadPoolExecutor(max_workers=4) as pool:
                calls = list(pool.map(lambda _: foreground.person_proposal(image, None), range(8)))
        self.assertTrue(all(name == 'vision_memory' for _, name in calls))

    def test_unresponsive_git_is_unknown_not_clean(self):
        with patch('batch_color.runtime.subprocess.check_output',
                   side_effect=subprocess.TimeoutExpired('git',2)) as call:
            self.assertIsNone(_git_identity(self.root)['working_tree_has_changes'])
            self.assertIn('timeout',call.call_args.kwargs)

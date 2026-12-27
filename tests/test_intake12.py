import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from batch_color import batch_paths
from batch_color.console import MODES, build_jobs


class Intake12Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.photos = self.root / 'photos'
        self.photos.mkdir()
        self.ref = self.photo(self.root / 'reference.png')
        self.photo(self.photos / 'one.png')
        self.output = self.root / 'out'

    def photo(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (64, 80), (160, 151, 140)).save(path)
        return path

    def sku(self, path):
        self.photo(path / '指定场景.png')
        self.photo(path / '成品动作1.png')
        return path

    def test_webp_is_discovered_in_same_reference_batch(self):
        self.photo(self.photos / 'two.webp')
        jobs = build_jobs(self.photos, self.ref, self.output, mode=MODES[1])
        self.assertEqual([p.name for p in jobs[0].sources], ['one.png', 'two.webp'])

    def test_root_sku_does_not_hide_nested_sku(self):
        self.sku(self.photos)
        self.sku(self.photos / 'second')
        with patch('batch_color.console.vision_kernel', return_value=True):
            jobs = build_jobs(self.photos, '', self.output, mode=MODES[2])
        self.assertEqual(len(jobs), 2)
        self.assertEqual(sum(len(j.sources) for j in jobs), 2)

    def test_ignored_entries_are_reported_without_another_question(self):
        self.sku(self.photos / 'A')
        self.photo(self.photos / 'unmatched' / 'sample.png')
        (self.photos / 'note.txt').write_text('note')
        with patch('batch_color.console.vision_kernel', return_value=True):
            jobs = build_jobs(self.photos, '', self.output, mode=MODES[2])
        self.assertIn('unmatched', str(jobs[0].notices))
        self.assertIn('note.txt', str(jobs[0].notices))

    def test_unsupported_named_action_refuses_before_any_output(self):
        self.sku(self.photos / 'A')
        self.photo(self.photos / 'A' / '成品动作2.gif')
        with patch('batch_color.console.vision_kernel', return_value=True):
            with self.assertRaisesRegex(ValueError, '成品动作2.gif'):
                build_jobs(self.photos, '', self.output, mode=MODES[2])
        self.assertFalse(self.output.exists())

    def test_sku_unicode_collision_is_rejected(self):
        path = self.sku(self.photos / 'A')
        self.photo(path / '成品动作é.png')
        self.photo(path / '成品动作e\u0301.jpg')
        with self.assertRaisesRegex(ValueError, 'collid'):
            batch_paths._inputs(path.parent, path.name)

    def test_loose_unicode_collision_is_rejected_before_writes(self):
        self.photo(self.photos / 'caf\u00e9.png')
        self.photo(self.photos / 'cafe\u0301.jpg')
        with self.assertRaises(ValueError):
            build_jobs(self.photos, self.ref, self.output, mode=MODES[1])
        self.assertFalse(self.output.exists())

    def test_same_named_root_and_child_sku_outputs_are_rejected(self):
        self.sku(self.photos)
        self.sku(self.photos / self.photos.name)
        with patch('batch_color.console.vision_kernel', return_value=True):
            with self.assertRaisesRegex(ValueError, '目录名冲突'):
                build_jobs(self.photos, '', self.output, mode=MODES[2])

    def test_reference_and_mask_use_the_same_trusted_policy(self):
        archive = self.root / 'volume'
        entry = self.root / 'entries'
        entry.mkdir()
        target = self.photo(archive / 'target.png')
        reference = self.photo(archive / 'reference.png')
        mask = archive / 'mask.png'
        Image.new('L', (64, 80), 255).save(mask)
        for real in [target, reference, mask]:
            (entry / real.name).symlink_to(real)
        with patch.object(batch_paths, '_archive_volume', return_value=archive), \
                patch.object(batch_paths, '_archive_entry_roots', return_value=(entry,)):
            job = build_jobs(entry / target.name, entry / reference.name, self.output,
                             mode=MODES[0], source_mask=str(entry / mask.name))[0]
        self.assertEqual(job.sources, [target])
        self.assertEqual(job.reference, reference)
        self.assertEqual(job.masks, {target: mask})

    def test_trusted_link_still_requires_the_archive_to_be_mounted(self):
        entry = self.root / 'entries'
        entry.mkdir()
        target = self.photo(self.root / 'volume' / 'one.png')
        link = entry / 'one.png'
        link.symlink_to(target)
        with patch.object(batch_paths, '_archive_entry_roots', return_value=(entry,)), \
                patch.object(Path, 'is_mount', return_value=False):
            with self.assertRaisesRegex(ValueError, 'MacArchive'):
                batch_paths._resolve_input(link)

    def test_trusted_directory_link_is_normalized_before_discovery(self):
        archive = self.root / 'volume'
        self.sku(archive / 'A')
        entries = self.root / 'entries'
        entries.mkdir()
        link = entries / 'all'
        link.symlink_to(archive, target_is_directory=True)
        with patch.object(batch_paths, '_archive_volume', return_value=archive), \
                patch.object(batch_paths, '_archive_entry_roots', return_value=(entries,)), \
                patch('batch_color.console.vision_kernel', return_value=True):
            job = build_jobs(link, '', self.output, mode=MODES[2])[0]
        self.assertEqual(job.sources, [archive / 'A' / '成品动作1.png'])

    def test_nonregular_input_is_rejected_without_opening(self):
        import os
        fifo = self.root / 'pipe.png'
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            batch_paths._resolve_input(fifo)

    def test_terminal_does_not_hide_an_output_symlink(self):
        from batch_color.console import main, Job
        archive = self.root / 'volume'
        archive.mkdir()
        output = self.root / 'output-alias'
        output.symlink_to(archive, target_is_directory=True)
        with patch('builtins.input', side_effect=['1', str(self.ref), str(self.ref), str(output), 'n']), \
                patch.object(Job, 'run') as run:
            with self.assertRaisesRegex(ValueError, 'Symlinks'):
                main()
        run.assert_not_called()

    def test_lowercase_suffix_and_case_collision_remain_supported_or_blocked(self):
        path = self.sku(self.photos / 'A')
        self.photo(path / '成品动作T.WEBP')
        self.photo(path / '成品动作t.jpg')
        with self.assertRaisesRegex(ValueError, 'collid'):
            batch_paths._inputs(path.parent, path.name)

    def test_archive_default_stays_local_and_does_not_follow_old_output_alias(self):
        from batch_color.console import _default_output_parent
        downloads = self.root / 'Downloads'
        downloads.mkdir()
        alias = downloads / 'ECHO校色输出'
        alias.symlink_to(self.photos, target_is_directory=True)
        with patch.object(Path, 'home', return_value=self.root):
            candidate = _default_output_parent(Path('/Volumes/MacArchive/input/one.png'))
        self.assertEqual(candidate, downloads / 'ECHO校色输出_本机')
        self.assertFalse(candidate.is_symlink())
        self.assertFalse(candidate.exists())
        self.assertEqual(_default_output_parent(self.photos / 'one.png'), self.photos / 'ECHO输出')

    def test_trusted_archive_link_resolves_to_regular_real_input(self):
        archive = self.root / 'volume'
        entry = self.root / 'entries'
        entry.mkdir()
        target = self.photo(archive / 'a.png')
        link = entry / 'a.png'
        link.symlink_to(target)
        with patch.object(batch_paths, '_archive_volume', return_value=archive), \
                patch.object(batch_paths, '_archive_entry_roots', return_value=(entry,)):
            self.assertEqual(batch_paths._resolve_input(link), target)
            jobs = build_jobs(link, self.ref, self.output, mode=MODES[0])
            self.assertEqual(jobs[0].sources, [target])
        self.assertEqual(target.stat().st_size, link.stat().st_size)

    def test_archive_input_cannot_escape_mount_or_authorize_other_links(self):
        archive = self.root / 'volume'
        entry = self.root / 'entries'
        entry.mkdir()
        archive.mkdir()
        rogue = self.root / 'rogue.png'
        rogue.symlink_to(self.ref)
        escaped = entry / 'a.png'
        escaped.symlink_to(self.ref)
        other = self.root / 'other.png'
        other.symlink_to(self.photo(archive / 'one.png'))
        with patch.object(batch_paths, '_archive_volume', return_value=archive), \
                patch.object(batch_paths, '_archive_entry_roots', return_value=(entry,)):
            for path in [rogue, escaped, other]:
                with self.assertRaises(ValueError):
                    batch_paths._resolve_input(path)

    def test_symlinked_output_is_rejected_even_for_archive_input(self):
        archive = self.root / 'volume'
        archive.mkdir()
        destination = self.root / 'alias'
        destination.symlink_to(archive, target_is_directory=True)
        with self.assertRaises(ValueError):
            build_jobs(self.photos, self.ref, destination / 'new', mode=MODES[1])

    def test_reusable_risk_printer_covers_colour_and_garment(self):
        from batch_color.console import print_review
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_review({'color_review': {'one.png': ['衣料色差增加']},
                          'edge_review': {'one.png': ['suspected_filled_gap']},
                          'garment_calibration': {'status': 'unverified'},
                          'within_person_tolerance': False}, 'A')
        value = out.getvalue()
        for token in ['衣料色差增加', 'one.png', '空隙', '人物色彩差异', '服装']:
            self.assertIn(token, value)


if __name__ == '__main__':
    unittest.main()

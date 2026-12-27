import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from batch_color.console import MODES,build_jobs,read_path


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.src=self.root/'images';self.src.mkdir()
        self.reference=self.root/'reference.png';Image.new('RGB',(64,80),(150,145,140)).save(self.reference)
        self.photo=self.src/'image.png';Image.new('RGB',(64,80),(165,150,145)).save(self.photo)
        self.output=self.root/'output'

    def test_single_job_really_runs_existing_cli_without_changing_original(self):
        original=self.photo.read_bytes()
        jobs=build_jobs(self.photo,self.reference,self.output,mode=MODES[0],person=False)
        self.assertFalse(self.output.exists())
        with patch('batch_color.console.vision_kernel',return_value=None), \
                patch('batch_color.console.find_vision_helper', return_value=None), \
                patch('batch_color.masking.find_vision_helper',return_value=None):
            jobs[0].run()
        self.assertEqual(self.photo.read_bytes(),original)
        self.assertTrue((self.output/'image.png').is_file())
        self.assertTrue((self.output/'image-comparison.jpg').is_file())

    def test_batch_requires_complete_distinct_masks_before_start(self):
        masks=self.root/'masks';masks.mkdir()
        with self.assertRaises(ValueError):
            build_jobs(self.src,self.reference,self.output,mode=MODES[1],source_mask=str(masks))
        Image.new('L',(64,80),255).save(masks/'image.png')
        jobs=build_jobs(self.src,self.reference,self.output,mode=MODES[1],source_mask=str(masks))
        self.assertEqual(jobs[0].masks, {self.photo: masks/'image.png'});self.assertEqual(len(jobs),1)
        Image.new('RGB',(64,80)).save(self.src/'image.jpg')
        with self.assertRaises(ValueError):build_jobs(self.src,self.reference,self.output,mode=MODES[1])

    def test_existing_or_nested_output_is_refused(self):
        with self.assertRaises(ValueError):build_jobs(self.src,self.reference,self.src/'new',mode=MODES[1])
        self.output.mkdir()
        with self.assertRaises(FileExistsError):build_jobs(self.photo,self.reference,self.output,mode=MODES[0])

    def test_missing_reference_cannot_silently_skip_a_sku(self):
        for folder in ('good', 'missing'):
            path = self.src / folder
            path.mkdir()
            (path / '成品动作1.png').write_bytes(self.photo.read_bytes())
        (self.src / 'good' / '指定场景.png').write_bytes(self.reference.read_bytes())
        with patch('batch_color.console.vision_kernel', return_value=True):
            with self.assertRaisesRegex(ValueError, 'missing'):
                build_jobs(self.src, '', self.output, mode=MODES[2])
        self.assertFalse(self.output.exists())

    def test_flagged_set_is_visible_in_console(self):
        from batch_color.console import main, Job
        job = Job([self.photo], self.reference, self.output, MODES[2], True, {})
        with patch('builtins.input', side_effect=['2', str(self.src), str(self.output)]), \
                patch('batch_color.console.build_jobs', return_value=[job]), \
                patch.object(Job, 'run', return_value=(self.output, {'within_person_tolerance': False,
                    'reference_mask': {'review_reasons': ['edge_missing_support']},
                    'edge_review': {'01.png': ['suspected_filled_gap']}})), \
                patch('builtins.print') as log:
            main()
        self.assertIn('人物色彩差异超限', str(log.call_args_list))
        self.assertIn('01.png 需要复核边缘', str(log.call_args_list))
        self.assertIn('检查参考图', str(log.call_args_list))

    def test_reference_in_input_folder_is_excluded(self):
        other=self.src/'other.png';Image.new('RGB',(64,80)).save(other)
        jobs=build_jobs(self.src,self.photo,self.output,mode=MODES[1])
        self.assertEqual(len(jobs),1);self.assertEqual(jobs[0].sources,[other])

    def test_sku_uses_existing_two_region_cli_and_requires_native_backend(self):
        sku=self.src/'example';sku.mkdir()
        Image.new('RGB',(64,80)).save(sku/'指定场景.png')
        Image.new('RGB',(64,80)).save(sku/'成品动作1.png')
        with patch('batch_color.console.find_vision_helper',return_value=None), patch('batch_color.console.vision_kernel', return_value=None):
            with self.assertRaises(ValueError):build_jobs(self.src,'',self.output,mode=MODES[2])
        with patch('batch_color.console.find_vision_helper',return_value=Path('helper')):
            jobs=build_jobs(self.src,'',self.output,mode=MODES[2])
        self.assertEqual(len(jobs),1)
        with patch('batch_color.console.run_fast_batch') as run:
            jobs[0].run()
            self.assertTrue(run.call_args.kwargs['shared'])
            self.assertEqual(run.call_args.args[1], sku/'指定场景.png')

    def test_batch_is_one_in_process_job_for_one_reference(self):
        other = self.src/'other.png'
        Image.new('RGB',(64,80)).save(other)
        jobs=build_jobs(self.src,self.reference,self.output,mode=MODES[1],person=False)
        self.assertEqual(len(jobs),1)
        with patch('batch_color.console.vision_kernel',return_value=True), \
                patch('batch_color.console.run_fast_batch') as run:
            jobs[0].run()
            self.assertEqual(run.call_count,1)
            self.assertEqual(run.call_args.args[0], [self.photo,other])
            self.assertEqual(run.call_args.kwargs['person_strength'],0.)

    def test_terminal_drag_path_and_default_are_parsed_without_shell(self):
        with patch('builtins.input',return_value='/tmp/a\\ b/image.png '):
            self.assertEqual(read_path(''),'/tmp/a b/image.png')
        with patch('builtins.input',return_value=''):
            self.assertEqual(read_path('',str(self.root)),str(self.root))
        with patch('builtins.input',return_value=str(self.root/'new output folder')):
            self.assertEqual(read_path(''),str(self.root/'new output folder'))


if __name__=='__main__':unittest.main()

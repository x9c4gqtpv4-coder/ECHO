import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from batch_color.console import MODES,build_jobs,cli_command,read_path
from batch_color.cli import main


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
        with patch('batch_color.masking.find_vision_helper',return_value=None):
            self.assertEqual(main(jobs[0][4:]),0)
        self.assertEqual(self.photo.read_bytes(),original)
        self.assertTrue((self.output/'image.png').is_file())
        self.assertTrue((self.output/'image-comparison.jpg').is_file())

    def test_batch_requires_complete_distinct_masks_before_start(self):
        masks=self.root/'masks';masks.mkdir()
        with self.assertRaises(ValueError):
            build_jobs(self.src,self.reference,self.output,mode=MODES[1],source_mask=str(masks))
        Image.new('L',(64,80),255).save(masks/'image.png')
        jobs=build_jobs(self.src,self.reference,self.output,mode=MODES[1],source_mask=str(masks))
        self.assertIn('--background-mask',jobs[0]);self.assertEqual(len(jobs),1)
        Image.new('RGB',(64,80)).save(self.src/'image.jpg')
        with self.assertRaises(ValueError):build_jobs(self.src,self.reference,self.output,mode=MODES[1])

    def test_existing_or_nested_output_is_refused(self):
        with self.assertRaises(ValueError):build_jobs(self.src,self.reference,self.src/'new',mode=MODES[1])
        self.output.mkdir()
        with self.assertRaises(FileExistsError):build_jobs(self.photo,self.reference,self.output,mode=MODES[0])

    def test_reference_in_input_folder_is_excluded(self):
        other=self.src/'other.png';Image.new('RGB',(64,80)).save(other)
        jobs=build_jobs(self.src,self.photo,self.output,mode=MODES[1])
        self.assertEqual(len(jobs),1);self.assertIn(str(other),jobs[0])

    def test_sku_uses_existing_two_region_cli_and_requires_native_backend(self):
        sku=self.src/'example';sku.mkdir()
        Image.new('RGB',(64,80)).save(sku/'指定场景.png')
        Image.new('RGB',(64,80)).save(sku/'成品动作1.png')
        with patch('batch_color.console.find_vision_helper',return_value=None):
            with self.assertRaises(ValueError):build_jobs(self.src,'',self.output,mode=MODES[2])
        with patch('batch_color.console.find_vision_helper',return_value=Path('helper')):
            jobs=build_jobs(self.src,'',self.output,mode=MODES[2])
        self.assertEqual(len(jobs),1);self.assertIn('sku-pilot',jobs[0])
        self.assertIn('person-background',jobs[0]);self.assertNotIn('sku-precision',jobs[0])

    def test_frozen_workers_reenter_the_bundled_cli(self):
        with patch('sys.frozen',True,create=True):
            self.assertEqual(cli_command()[1:],['--cli'])

    def test_terminal_drag_path_and_default_are_parsed_without_shell(self):
        with patch('builtins.input',return_value='/tmp/a\\ b/image.png '):
            self.assertEqual(read_path(''),'/tmp/a b/image.png')
        with patch('builtins.input',return_value=''):
            self.assertEqual(read_path('',str(self.root)),str(self.root))
        with patch('builtins.input',return_value=str(self.root/'new output folder')):
            self.assertEqual(read_path(''),str(self.root/'new output folder'))


if __name__=='__main__':unittest.main()

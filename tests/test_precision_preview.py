import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from batch_color.precision_preview import create_image_previews, build_gallery
from batch_color.image_io_high_precision import save_high_precision


class PrecisionPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source image.png'
        self.output = self.root / 'corrected.png'
        self.reference = self.root / 'reference.png'
        Image.new('RGB', (120, 160), (130, 110, 90)).save(self.source)
        Image.new('RGB', (120, 160), (120, 110, 100)).save(self.output)
        Image.new('RGB', (150, 100), (110, 110, 110)).save(self.reference)
        self.dest = self.root / 'previews'

    def tearDown(self):
        self.temporary.cleanup()

    def test_triptych_gallery_and_detail_preserve_originals(self):
        originals = {p: hashlib.sha256(p.read_bytes()).digest() for p in (self.source, self.output, self.reference)}
        record = create_image_previews(self.source, self.output, self.reference, self.dest,
                                       base=self.source, regions={'face': (.2, .1, .4, .3)}, label='测试01')
        self.assertTrue(Path(record['triptych']).is_file())
        self.assertEqual(len(record['details']), 1)
        self.assertEqual(record['details'][0]['panels'], ['source', 'base', 'refined'])
        gallery = build_gallery([record], self.dest, title='Two SKU tests')
        self.assertTrue(Path(gallery['html']).is_file())
        self.assertTrue(Path(gallery['contact_sheet']).is_file())
        for path, digest in originals.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)

    def test_bad_region_and_dimension_mismatch_fail_before_output(self):
        for box in ((.9, .1, .2, .2), (0, 0, np.nan, .2), (0, 0, 0, .2), (1, 2, 3)):
            with self.assertRaises(ValueError):
                create_image_previews(self.source, self.output, self.reference, self.dest, regions={'face': box})
        Image.new('RGB', (121, 160)).save(self.output)
        with self.assertRaises(ValueError):
            create_image_previews(self.source, self.output, self.reference, self.dest)
        self.assertFalse(self.dest.exists())

    def test_mask_crop_requires_correct_size_and_nonempty_evidence(self):
        mask = self.root / 'mask.png'
        Image.new('L', (120, 160)).save(mask)
        record = create_image_previews(self.source, self.output, self.reference, self.dest,
                                       crop_mask_paths={'face': mask})
        self.assertEqual(record['details'], [])
        self.assertIn('empty_crop_mask:face', record['warnings'])
        Image.new('L', (40, 40), 255).save(mask)
        with self.assertRaises(ValueError):
            create_image_previews(self.source, self.output, self.reference, self.root / 'bad', crop_mask_paths={'face': mask})

    def test_html_escapes_labels_and_uses_only_local_resources(self):
        record = create_image_previews(self.source, self.output, self.reference, self.dest,
                                       label='<script>alert(1)</script>')
        gallery = build_gallery([record], self.dest, title='A & B <test>')
        html = Path(gallery['html']).read_text()
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('A &amp; B &lt;test&gt;', html)
        self.assertNotIn('https://', html)
        self.assertNotIn('http://', html)
        self.assertNotIn('file://', html)
        self.assertIn('source%20image.png', html)

    def test_rgb16_master_preview_and_no_overwrite(self):
        self.output.unlink()
        save_high_precision(np.full((160, 120, 3), .5, np.float32), self.output)
        record = create_image_previews(self.source, self.output, self.reference, self.dest)
        with Image.open(record['triptych']) as image:
            self.assertEqual(image.mode, 'RGB')
            self.assertLessEqual(image.width, 2400)
        with self.assertRaises(FileExistsError):
            create_image_previews(self.source, self.output, self.reference, self.dest)


if __name__ == '__main__':
    unittest.main()

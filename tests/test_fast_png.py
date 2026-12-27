import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image, ImageCms

from batch_color import fast_png


class FastPngTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name) / 'new folder'
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

    def assert_round_trip(self, image, profile=None):
        path = self.directory / f'{image.mode}-{image.size}.png'
        digest = fast_png.write_png(image, path, profile)
        self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        with Image.open(path) as check:
            self.assertEqual(check.format, 'PNG')
            check.verify()  # Check all chunk CRCs, including the final IDAT.
        with Image.open(path) as check:
            self.assertEqual(check.mode, image.mode)
            self.assertEqual(check.size, image.size)
            self.assertEqual(check.info.get('icc_profile'), profile)
            self.assertNotIn('transparency', check.info)
            self.assertNotIn('exif', check.info)
            self.assertEqual(check.tobytes(), image.tobytes())

    def test_parallel_stripes_are_lossless_with_odd_sizes_and_hidden_rgb(self):
        random = np.random.default_rng(61)
        with patch.object(fast_png, '_MIN_PIXELS', 0), patch.object(
                Image.Image, 'save', side_effect=AssertionError('unexpected fallback')):
            for size in [(1, 1), (1, 7), (23, 1), (497, 563)]:
                for mode in ('L', 'RGB', 'RGBA'):
                    with self.subTest(mode=mode, size=size):
                        pixels = random.bytes(size[0] * size[1] * len(mode))
                        image = Image.frombytes(mode, size, pixels)
                        if mode == 'RGBA':
                            image.putpixel((0, 0), (221, 12, 202, 0))
                        self.assert_round_trip(image, self.icc)

    def test_small_images_and_grayscale_masks(self):
        for mode in ('L', 'RGB', 'RGBA'):
            image = Image.new(mode, (15, 17))
            image.info['icc_profile'] = b'profile not requested'
            image.info['exif'] = b'private metadata'
            image.info['transparency'] = (0, 0, 0)
            self.assert_round_trip(image)

    def test_full_size_all_modes_use_parallel_path(self):
        with patch.object(Image.Image, 'save', side_effect=AssertionError('unexpected fallback')):
            self.assert_round_trip(Image.new('L', (1411, 951), 70))
            self.assert_round_trip(Image.new('RGB', (1025, 1031), 'navy'))
            self.assert_round_trip(Image.new('RGBA', (1181, 899), (33, 72, 1, 0)), self.icc)

    def test_stripe_failure_restarts_standard_encoder(self):
        with patch.object(fast_png, '_MIN_PIXELS', 0), patch.object(
                fast_png, '_compress', side_effect=zlib.error('unavailable')):
            self.assert_round_trip(Image.new('RGB', (41, 29), 'orange'), self.icc)

    def test_round_trip_regressions_abort_and_discard_the_unverified_file(self):
        image = Image.new('RGBA', (5, 7), (250, 20, 83, 0))
        path = self.directory / 'candidate.png'
        for bad_image in [Image.new('RGBA', image.size, (249, 20, 83, 0)), image.copy()]:
            if bad_image.tobytes() != image.tobytes():
                bad_image.info['icc_profile'] = self.icc
            with patch.object(Image, 'open', return_value=bad_image):
                with self.assertRaisesRegex(RuntimeError, 'round-trip'):
                    fast_png.write_png(image, path, self.icc)
                self.assertFalse(path.exists())

    def test_existing_file_and_unsupported_precision_are_protected(self):
        path = self.directory / 'protected.png'
        self.directory.mkdir()
        path.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            fast_png.write_png(Image.new('L', (3, 4)), path)
        self.assertEqual(path.read_bytes(), b'keep')
        with self.assertRaises(ValueError):
            fast_png.write_png(Image.new('I;16', (3, 4)), self.directory / 'wrong.png')

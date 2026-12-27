import tempfile
import struct
import unittest
import zlib
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageCms, ImageOps

from batch_color.image_io_high_precision import load_high_precision, save_high_precision


class HighPrecisionIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_true_rgb16_png_roundtrip_preserves_low_bits_and_icc(self):
        u16 = np.arange(12*20*3, dtype=np.uint16).reshape(12, 20, 3) + 22000
        path = self.root/'rgb16.png'
        report = save_high_precision(u16.astype(np.float32)/65535, path)
        decoded = load_high_precision(path)
        np.testing.assert_array_equal(np.rint(decoded.rgb*65535).astype(np.uint16), u16)
        self.assertEqual(report['bit_depth'], 16)
        self.assertEqual(decoded.metadata['original_bit_depth'], 16)
        self.assertEqual(decoded.rgb.dtype, np.float32)
        self.assertTrue(decoded.metadata['icc_sha256'])
        with Image.open(path) as opened:
            self.assertTrue(opened.info['icc_profile'])

    def test_generated_png16_inflates_only_once_and_still_checks_exact_stream(self):
        from batch_color.image_io_high_precision import _png16
        rgb = np.random.default_rng(81).random((291, 31, 3))
        path = self.root/'single.png'
        backend = Mock()
        backend.imdecode.side_effect = AssertionError('redundant OpenCV decode')
        with (patch.dict('sys.modules', {'cv2':backend}),
              patch('PIL.PngImagePlugin.PngImageFile.load', side_effect=AssertionError('redundant Pillow decode'))):
            save_high_precision(rgb,path)
            decoded = load_high_precision(path)
        np.testing.assert_array_equal(np.rint(decoded.rgb*65535),np.rint(rgb*65535))
        for stream in (zlib.compress(bytes(7))+b'unused', zlib.compress(bytes([5])+bytes(6))):
            chunks = {b'IHDR':[struct.pack('>IIBBBBB',1,1,16,2,0,0,0)],b'IDAT':[stream]}
            with self.assertRaises(ValueError):
                _png16(b'',chunks)

    def test_png16_metadata_keeps_exif_orientation(self):
        path = self.root/'oriented.png'
        pixels = np.arange(5*8*3,dtype=np.uint16).reshape(5,8,3)
        exif = Image.Exif(); exif[274] = 6
        self.png16_fixture(path,pixels,2,[(b'eXIf',exif.tobytes()[6:])])
        decoded = load_high_precision(path)
        self.assertEqual(decoded.metadata['original_orientation'],6)
        np.testing.assert_array_equal(np.rint(decoded.rgb*65535),np.rot90(pixels,-1))

    def test_true_rgb16_tiff_roundtrip_and_orientation(self):
        u16 = np.arange(12*20*3, dtype=np.uint16).reshape(12, 20, 3) + 31000
        path = self.root/'rgb16.tiff'
        save_high_precision(u16.astype(np.float32)/65535, path)
        decoded = load_high_precision(path)
        np.testing.assert_array_equal(np.rint(decoded.rgb*65535).astype(np.uint16), u16)
        self.assertEqual(decoded.metadata['original_bit_depth'], 16)
        original = path.read_bytes()
        expected = [u16, u16[:,::-1], u16[::-1,::-1], u16[::-1],
                    u16.transpose(1,0,2), np.rot90(u16,-1),
                    u16.transpose(1,0,2)[::-1,::-1], np.rot90(u16,1)]
        for orientation in range(1, 9):
            data = bytearray(original)
            count = struct.unpack_from('<H', data, 8)[0]
            for i in range(count):
                p = 10+i*12
                if struct.unpack_from('<H', data, p)[0] == 274:
                    struct.pack_into('<I', data, p+8, orientation)
            path.write_bytes(data)
            decoded = load_high_precision(path)
            np.testing.assert_array_equal(np.rint(decoded.rgb*65535).astype(np.uint16), expected[orientation-1])

    def png16_fixture(self, path, pixels, kind, extras=()):
        def chunk(name, value):
            return struct.pack('>I',len(value))+name+value+struct.pack('>I',zlib.crc32(name+value))
        h,w = pixels.shape[:2]
        data = b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,16,kind,0,0,0))
        for name, value in extras:
            data += chunk(name,value)
        raw = b''.join(b'\0'+row.astype('>u2').tobytes() for row in pixels)
        path.write_bytes(data+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

    def test_high_bit_alpha_gray_and_explicit_colour_metadata(self):
        rgb = np.full((12,20,3), 40001, np.uint16)
        rgba = np.concatenate([rgb, np.full((12,20,1),65535,np.uint16)],axis=-1)
        path = self.root/'alpha16.png'
        self.png16_fixture(path,rgba,6)
        np.testing.assert_array_equal(np.rint(load_high_precision(path).rgb*65535),rgb)
        rgba[0,0,3] = 65534
        self.png16_fixture(path,rgba,6)
        with self.assertRaisesRegex(ValueError,'Transparent'):
            load_high_precision(path)
        gray = np.full((12,20), 20481, np.uint16)
        self.png16_fixture(path,gray,0)
        np.testing.assert_array_equal(np.rint(load_high_precision(path).rgb*65535),np.repeat(gray[...,None],3,axis=-1))
        self.png16_fixture(path,rgb,2,[(b'gAMA',struct.pack('>I',100000))])
        with self.assertRaisesRegex(ValueError,'gamma'):
            load_high_precision(path)
        self.png16_fixture(path,rgb,2,[(b'cHRM',struct.pack('>8I',*[12345]*8))])
        with self.assertRaisesRegex(ValueError,'primaries'):
            load_high_precision(path)
        self.png16_fixture(path,rgb,2,[(b'iCCP',b'bad\0\0'+zlib.compress(b'invalid'))])
        with self.assertRaisesRegex(ValueError,'ICC'):
            load_high_precision(path)

    def test_png16_numpy_fallback_handles_all_filters(self):
        values = (np.arange(5*12*3, dtype=np.uint16)*331).reshape(5, 12, 3)
        rows = values.astype('>u2').view(np.uint8).reshape(5, -1)
        records = []
        for method, row in enumerate(rows):
            prev = rows[method-1] if method else np.zeros_like(row)
            encoded = bytearray()
            for j, value in enumerate(row):
                a, b = int(row[j-6]) if j >= 6 else 0, int(prev[j])
                c = int(prev[j-6]) if j >= 6 else 0
                if method == 0:
                    predictor = 0
                elif method == 1:
                    predictor = a
                elif method == 2:
                    predictor = b
                elif method == 3:
                    predictor = (a+b)//2
                else:
                    p = a+b-c
                    distances = [abs(p-a), abs(p-b), abs(p-c)]
                    predictor = (a, b, c)[distances.index(min(distances))]
                encoded.append((int(value)-predictor) % 256)
            records.append(bytes([method])+encoded)
        def chunk(name, value):
            return struct.pack('>I', len(value))+name+value+struct.pack('>I', zlib.crc32(name+value))
        data = b'\x89PNG\r\n\x1a\n'
        data += chunk(b'IHDR', struct.pack('>IIBBBBB', 12, 5, 16, 2, 0, 0, 0))
        data += chunk(b'IDAT', zlib.compress(b''.join(records)))+chunk(b'IEND', b'')
        path = self.root/'filters16.png'; path.write_bytes(data)
        with patch.dict('sys.modules', {'cv2': None}):
            decoded = load_high_precision(path)
        np.testing.assert_array_equal(np.rint(decoded.rgb*65535).astype(np.uint16), values)

    def test_high_bit_icc_does_not_take_eight_bit_fallback(self):
        from batch_color.image_io_high_precision import _write_png
        path = self.root/'lab16.png'
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('LAB')).tobytes()
        _write_png(path, np.full((12,20,3), 20001, np.uint16), 16, icc)
        with self.assertRaisesRegex(ValueError, '16-bit noncanonical ICC'):
            load_high_precision(path)

    def test_explicit_hdr_metadata_is_not_assumed_srgb(self):
        pixels = np.full((12,20,3),32768,np.uint16)
        path = self.root/'hdr.png'
        for name, body in [(b'cICP',bytes([9,16,0,1])),(b'mDCv',b'\0'*24),(b'cLLi',b'\0'*8)]:
            self.png16_fixture(path,pixels,2,[(name,body)])
            with self.assertRaisesRegex(ValueError,'CICP/HDR'):
                load_high_precision(path)

    def test_eight_bit_lossless_identity(self):
        u8 = np.arange(12*20*3, dtype=np.uint16).reshape(12, 20, 3).astype(np.uint8)
        source = self.root/'source.png'
        Image.fromarray(u8).save(source)
        decoded = load_high_precision(source)
        out = self.root/'result.png'
        save_high_precision(decoded.rgb, out, bit_depth=8)
        np.testing.assert_array_equal(np.rint(load_high_precision(out).rgb*255).astype(np.uint8), u8)
        out = self.root/'result.tiff'
        save_high_precision(decoded.rgb, out, bit_depth=8)
        np.testing.assert_array_equal(np.rint(load_high_precision(out).rgb*255).astype(np.uint8), u8)

    def test_orientation_once_and_valid_embedded_profile(self):
        arr = np.arange(12*20*3, dtype=np.uint16).reshape(12, 20, 3).astype(np.uint8)
        for orientation in range(1, 9):
            path = self.root/f'exif{orientation}.jpg'
            exif = Image.Exif(); exif[274] = orientation
            Image.fromarray(arr).save(path, exif=exif)
            decoded = load_high_precision(path)
            with Image.open(path) as opened:
                expected = np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))
            np.testing.assert_array_equal(np.rint(decoded.rgb*255).astype(np.uint8), expected)
            self.assertEqual(decoded.metadata['original_orientation'], orientation)

    def test_no_overwrite_invalid_pixels_or_hidden_transparency(self):
        rgb = np.full((12, 20, 3), .5, dtype=np.float32)
        out = self.root/'out.png'
        save_high_precision(rgb, out)
        original = out.read_bytes()
        with self.assertRaises(FileExistsError):
            save_high_precision(rgb, out)
        self.assertEqual(out.read_bytes(), original)
        for bad in [rgb*3, rgb*np.nan, np.ones((2, 2)), np.ones((0, 12, 3))]:
            with self.assertRaises(ValueError):
                save_high_precision(bad, self.root/'bad.png')
        alpha = self.root/'alpha.png'
        Image.new('RGBA', (12, 20), (10, 20, 30, 254)).save(alpha)
        with self.assertRaises(ValueError):
            load_high_precision(alpha)

    def test_corrupt_icc_or_png_crc_is_rejected(self):
        path = self.root/'badicc.png'
        Image.new('RGB', (12, 20)).save(path, icc_profile=b'invalid')
        with self.assertRaises(ValueError):
            load_high_precision(path)
        out = self.root/'valid.png'
        save_high_precision(np.full((12, 20, 3), .5), out)
        data = bytearray(out.read_bytes())
        i = data.index(b'IDAT')
        data[i+4] ^= 1
        out.write_bytes(data)
        with self.assertRaises(ValueError):
            load_high_precision(out)

    def test_output_suffix_and_depth_are_explicit(self):
        rgb = np.full((12, 20, 3), .5)
        with self.assertRaises(ValueError):
            save_high_precision(rgb, self.root/'out.jpg')
        with self.assertRaises(ValueError):
            save_high_precision(rgb, self.root/'out.png', bit_depth=12)


if __name__ == '__main__':
    unittest.main()

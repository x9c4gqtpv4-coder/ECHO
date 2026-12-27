"""Opt-in float sRGB I/O without silently reducing RGB16 to RGB8.

PNG16 (noninterlaced) and uncompressed chunky unsigned TIFF16 are decoded
directly. Output is RGB PNG/TIFF, 8 or 16 bits, with an embedded sRGB profile.
Eight-bit colour-managed inputs use the established canonical loader. A
noncanonical ICC on 16-bit input is refused: Pillow's RGB CMS path is 8-bit,
and pretending it preserves high precision would corrupt this contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import os
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np
from PIL import Image, ImageCms

from batch_color.image_io import load_srgb
from batch_color.safety import file_hash


_PNG = b'\x89PNG\r\n\x1a\n'
_MAX_PIXELS = 32_000_000
_MAX_FILE = 256*1024**2


@dataclass(frozen=True)
class HighPrecisionImage:
    rgb: np.ndarray
    metadata: dict[str, object]


def _srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def _profile_identity(data):
    # The dynamically generated standard profile changes its timestamp/id.
    normalized = bytearray(data)
    normalized[24:36] = b'\0'*12
    normalized[84:100] = b'\0'*16
    return bytes(normalized)


def _dimensions(width, height):
    if width < 1 or height < 1 or width*height > _MAX_PIXELS:
        raise ValueError('Image dimensions exceed the 32 megapixel I/O limit')


def _bounded_decompress(data, expected):
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, expected+1)
    except zlib.error as error:
        raise ValueError('Invalid compressed PNG data') from error
    if len(raw) != expected or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError('PNG decompressed size/stream does not match its declared dimensions')
    return raw


def _png_chunks(data):
    if not data.startswith(_PNG):
        raise ValueError('Invalid PNG signature')
    chunks, cursor, ended = {}, 8, False
    while cursor < len(data):
        if cursor+12 > len(data):
            raise ValueError('Truncated PNG chunk')
        n = struct.unpack_from('>I', data, cursor)[0]
        kind = data[cursor+4:cursor+8]
        if n > _MAX_FILE or cursor+12+n > len(data):
            raise ValueError('Invalid PNG chunk length')
        body = memoryview(data)[cursor+8:cursor+8+n]
        crc = struct.unpack_from('>I', data, cursor+8+n)[0]
        if zlib.crc32(body, zlib.crc32(kind)) & 0xffffffff != crc:
            raise ValueError('PNG chunk CRC mismatch')
        if kind == b'iCCP' and b'IDAT' in chunks:
            raise ValueError('PNG colour profile must precede pixel data')
        if not chunks and kind != b'IHDR':
            raise ValueError('PNG must start with IHDR')
        if kind in {b'acTL', b'fcTL', b'fdAT'}:
            raise ValueError('Animated PNG is not supported')
        if kind[:1].isupper() and kind not in {b'IHDR', b'PLTE', b'IDAT', b'IEND'}:
            raise ValueError('Unsupported critical PNG chunk')
        if kind != b'IDAT' and kind in chunks:
            # Repeated text chunks are valid; repeated colour/header chunks are not.
            if kind not in {b'tEXt', b'zTXt', b'iTXt'}:
                raise ValueError('Duplicate singleton PNG chunk')
        chunks.setdefault(kind, []).append(body)
        cursor += n+12
        if kind == b'IEND':
            if n or cursor != len(data):
                raise ValueError('Invalid PNG IEND/trailing bytes')
            ended = True
            break
    if not ended or b'IHDR' not in chunks or b'IDAT' not in chunks or len(chunks[b'IHDR'][0]) != 13:
        raise ValueError('Incomplete PNG')
    return chunks


def _png16(data, chunks):
    w, h, depth, kind, compression, filtering, interlace = struct.unpack('>IIBBBBB', chunks[b'IHDR'][0])
    _dimensions(w, h)
    if depth != 16 or kind not in {0, 2, 4, 6} or compression or filtering or interlace:
        raise ValueError('RGB16 reader supports noninterlaced, unsigned grayscale/RGB PNG only')
    if b'tRNS' in chunks:
        raise ValueError('Transparent PNG needs an explicit compositing policy')
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[kind]
    stride, bpp = w*channels*2, channels*2
    raw = _bounded_decompress(b''.join(chunks[b'IDAT']), (stride+1)*h)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride+1)
    shape = (h, w) if channels == 1 else (h, w, channels)
    if np.any(rows[:, 0] > 4):
        raise ValueError('Invalid PNG scanline filter')
    # ECHO writes filter 0. Its rows already contain verified pixel bytes,
    # including the low bits. Do not inflate the same stream again in OpenCV.
    if not np.any(rows[:, 0]):
        return rows[:, 1:].view('>u2').reshape(shape).astype(np.uint16), kind
    # The optional installed decoder accelerates PNG filtering but must return
    # uint16 exact dimensions; the pure NumPy/Python fallback is always usable.
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is not None and decoded.dtype == np.uint16 and decoded.shape == shape:
            if channels >= 3:
                decoded = decoded[..., [2, 1, 0, 3] if channels == 4 else [2, 1, 0]]
            return decoded, kind
    decoded = np.empty((h, stride), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint8)
    for i, packed in enumerate(rows):
        method, row = int(packed[0]), packed[1:].copy()
        if method == 1:
            row = np.cumsum(row.reshape(-1, bpp), axis=0, dtype=np.uint32).astype(np.uint8).ravel()
        elif method == 2:
            row = row+previous
        elif method in {3, 4}:
            for j in range(stride):
                a, b = int(row[j-bpp]) if j >= bpp else 0, int(previous[j])
                if method == 3:
                    prediction = (a+b)//2
                else:
                    c = int(previous[j-bpp]) if j >= bpp else 0
                    p = a+b-c
                    pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
                    prediction = a if pa <= pb and pa <= pc else b if pb <= pc else c
                row[j] = (int(row[j])+prediction) & 255
        elif method != 0:
            raise ValueError('Invalid PNG scanline filter')
        decoded[i], previous = row, row
    return decoded.view('>u2').reshape(shape).astype(np.uint16), kind


def _orient(rgb, orientation):
    if orientation == 2:
        return rgb[:, ::-1]
    if orientation == 3:
        return rgb[::-1, ::-1]
    if orientation == 4:
        return rgb[::-1]
    if orientation == 5:
        return np.swapaxes(rgb, 0, 1)
    if orientation == 6:
        return np.rot90(rgb, -1)
    if orientation == 7:
        return np.swapaxes(rgb, 0, 1)[::-1, ::-1]
    if orientation == 8:
        return np.rot90(rgb, 1)
    if orientation != 1:
        raise ValueError('Invalid EXIF orientation')
    return rgb


def _tiff16(path, opened):
    tags = opened.tag_v2
    # Pillow may expose orientation-adjusted dimensions for TIFF even before
    # pixel decoding. Strip storage always uses the raw IFD dimensions.
    width, height = int(tags[256]), int(tags[257])
    _dimensions(width, height)
    bits = tags.get(258, ())
    bits = (bits,) if isinstance(bits, int) else tuple(bits)
    formats = tags.get(339, (1,))
    formats = (formats,) if isinstance(formats, int) else tuple(formats)
    samples = int(tags.get(277, 1))
    if (not bits or any(b != 16 for b in bits) or any(f != 1 for f in formats)
            or tags.get(259, 1) != 1 or tags.get(284, 1) != 1 or tags.get(317, 1) != 1
            or tags.get(262) != 2 or samples not in {3, 4} or 322 in tags):
        raise ValueError('TIFF16 requires uncompressed chunky unsigned RGB/RGBA strips; export PNG16 otherwise')
    offsets, counts = tags.get(273, ()), tags.get(279, ())
    offsets = (offsets,) if isinstance(offsets, int) else tuple(offsets)
    counts = (counts,) if isinstance(counts, int) else tuple(counts)
    expected = width*height*samples*2
    if not offsets or len(offsets) != len(counts) or sum(counts) != expected:
        raise ValueError('TIFF16 strip byte counts mismatch')
    size = path.stat().st_size
    blocks = []
    with path.open('rb') as handle:
        signature = handle.read(4)
        if signature not in {b'II*\x00', b'MM\x00*'}:
            raise ValueError('TIFF16 supports classic TIFF only')
        for offset, count in zip(offsets, counts):
            if offset < 8 or count < 1 or offset+count > size:
                raise ValueError('Invalid TIFF16 strip offset')
            handle.seek(offset)
            blocks.append(handle.read(count))
    dtype = '<u2' if signature[:2] == b'II' else '>u2'
    result = np.frombuffer(b''.join(blocks), dtype=dtype).reshape(height, width, samples)
    return result, 6 if samples == 4 else 2


def load_high_precision(path):
    """Load canonical float32 sRGB without hidden high-bit quantization.

    High-bit inputs with ICC profiles other than this implementation's standard
    sRGB profile require an external high-precision CMS conversion first.
    Missing ICC is explicitly reported as an sRGB assumption.
    """
    path = Path(path)
    if path.stat().st_size > _MAX_FILE:
        raise ValueError('Input exceeds 256 MiB encoded file limit')
    chunks, raw = None, None
    with path.open('rb') as handle:
        signature = handle.read(8)
    if signature == _PNG:
        raw = path.read_bytes()
        chunks = _png_chunks(raw)
        # HDR/CICP is explicit colour-space evidence, not an untagged sRGB
        # image. This boundary has no HDR decoder/tone-mapper. Even an ICC
        # alongside it must not silently resolve conflicting declarations.
        if any(kind in chunks for kind in (b'cICP', b'mDCv', b'cLLi')):
            raise ValueError('PNG CICP/HDR metadata requires an explicit supported colour conversion')
        w, h = struct.unpack('>II', chunks[b'IHDR'][0][:8])
        _dimensions(w, h)
    with Image.open(path) as opened:
        _dimensions(*opened.size)
        if getattr(opened, 'n_frames', 1) != 1:
            raise ValueError('Multi-frame input is not supported')
        original_format = opened.format
        depth = 8
        if chunks is not None:
            depth = chunks[b'IHDR'][0][8]
        elif original_format == 'TIFF':
            bits = opened.tag_v2.get(258, (1,))
            depth = max((bits,) if isinstance(bits, int) else bits)
        if depth <= 8:
            # Established colour-managed 8-bit boundary; no high bits exist here.
            canonical, info = load_srgb(path)
            return HighPrecisionImage(np.asarray(canonical, dtype=np.float32)/255., {
                **asdict(info), 'working_space': 'encoded_sRGB_float32',
                'working_precision_preserved': True,
            })
        if depth != 16:
            raise ValueError('Only 8-bit or unsigned 16-bit inputs are supported')
        # Pillow's PNG getexif() inflates every scanline in search of late
        # metadata. Only bypass this when we have already excluded such chunks.
        plain_png = chunks is not None and chunks.keys() <= {b'IHDR', b'iCCP', b'IDAT', b'IEND'}
        orientation = 1 if plain_png else int(opened.getexif().get(274, 1))
        icc = opened.info.get('icc_profile')
        warnings = []
        if icc:
            try:
                profile = ImageCms.ImageCmsProfile(BytesIO(icc))
                name = ImageCms.getProfileName(profile).strip()
            except (OSError, ValueError, ImageCms.PyCMSError) as error:
                raise ValueError('Invalid ICC profile') from error
            if _profile_identity(icc) != _profile_identity(_srgb_profile()):
                raise ValueError('16-bit noncanonical ICC requires high-precision conversion; refusing an 8-bit CMS fallback')
        else:
            name = 'missing; assumed sRGB'
            warnings.append('missing_icc_assumed_srgb')
            if chunks and b'gAMA' in chunks:
                gamma = struct.unpack('>I', chunks[b'gAMA'][0])[0]
                if gamma != 45455:
                    raise ValueError('Non-sRGB PNG gamma requires an explicit high-precision colour conversion')
            if chunks and b'cHRM' in chunks:
                values = struct.unpack('>8I', chunks[b'cHRM'][0])
                if values != (31270,32900,64000,33000,30000,60000,15000,6000):
                    raise ValueError('Non-sRGB PNG primaries require an explicit high-precision colour conversion')
        if chunks is not None:
            pixels, kind = _png16(raw, chunks)
        elif original_format == 'TIFF':
            pixels, kind = _tiff16(path, opened)
        else:
            raise ValueError('Unsupported high-bit-depth format')
        if kind in {4, 6}:
            if np.any(pixels[..., -1] != 65535):
                raise ValueError('Transparent high-bit image needs an explicit compositing policy')
            pixels = pixels[..., :-1]
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=-1)
        elif pixels.shape[-1] == 1:
            pixels = np.repeat(pixels, 3, axis=-1)
        rgb = np.ascontiguousarray(_orient(pixels, orientation), dtype=np.float32)
        rgb /= 65535.
    return HighPrecisionImage(rgb, {
        'path': str(path), 'width': rgb.shape[1], 'height': rgb.shape[0],
        'original_format': original_format, 'original_bit_depth': 16,
        'original_orientation': orientation, 'source_profile': name,
        'icc_sha256': hashlib.sha256(icc).hexdigest() if icc else None,
        'converted_to_srgb': False, 'warnings': warnings,
        'working_space': 'encoded_sRGB_float32', 'working_precision_preserved': True,
    })


def _chunk(handle, kind, body):
    handle.write(struct.pack('>I', len(body)))
    handle.write(kind)
    handle.write(body)
    handle.write(struct.pack('>I', zlib.crc32(kind+body) & 0xffffffff))


def _write_png(path, pixels, depth, icc):
    height, width = pixels.shape[:2]
    with path.open('wb') as handle:
        handle.write(_PNG)
        _chunk(handle, b'IHDR', struct.pack('>IIBBBBB', width, height, depth, 2, 0, 0, 0))
        _chunk(handle, b'iCCP', b'sRGB\0\0'+zlib.compress(icc))
        encoder = zlib.compressobj(3)
        for row in pixels:
            encoded = encoder.compress(b'\0'+row.astype('>u2' if depth == 16 else np.uint8).tobytes())
            if encoded:
                _chunk(handle, b'IDAT', encoded)
        last = encoder.flush()
        if last:
            _chunk(handle, b'IDAT', last)
        _chunk(handle, b'IEND', b'')


def _write_tiff16(path, pixels, icc):
    height, width = pixels.shape[:2]
    count = 12
    bits_offset = 8+2+count*12+4
    icc_offset = bits_offset+6
    pixel_offset = icc_offset+len(icc)
    pixel_offset += pixel_offset % 2
    tags = [(256,4,1,width), (257,4,1,height), (258,3,3,bits_offset),
            (259,3,1,1), (262,3,1,2), (273,4,1,pixel_offset), (274,3,1,1),
            (277,3,1,3), (278,4,1,height), (279,4,1,width*height*6),
            (284,3,1,1), (34675,7,len(icc),icc_offset)]
    with path.open('wb') as handle:
        handle.write(b'II*\x00'+struct.pack('<I', 8))
        handle.write(struct.pack('<H', count))
        for tag, kind, n, value in tags:
            handle.write(struct.pack('<HHII', tag, kind, n, value))
        handle.write(struct.pack('<I', 0))
        handle.write(struct.pack('<HHH', 16,16,16))
        handle.write(icc)
        handle.write(b'\0'*(pixel_offset-handle.tell()))
        for row in pixels:
            handle.write(row.astype('<u2').tobytes())


def save_high_precision(rgb, path, *, bit_depth=16):
    """Atomically create a new lossless RGB PNG/TIFF and verify decoded pixels."""
    path = Path(path)
    if path.suffix.lower() not in {'.png', '.tif', '.tiff'}:
        raise ValueError('High-precision masters must be PNG or TIFF')
    if type(bit_depth) is not int or bit_depth not in {8, 16}:
        raise ValueError('Output bit_depth must be 8 or 16')
    values = np.asarray(rgb)
    if (values.ndim != 3 or values.shape[-1] != 3 or not values.size
            or not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1)):
        raise ValueError('Output must be finite HxWx3 sRGB in [0,1]')
    _dimensions(values.shape[1], values.shape[0])
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    maximum = (1 << bit_depth)-1
    pixels = np.empty(values.shape, dtype=np.uint16 if bit_depth == 16 else np.uint8)
    for start in range(0, len(values), 128):
        band = values[start:start+128].astype(np.float64)
        np.rint(band * maximum, out=pixels[start:start+128], casting='unsafe')
    icc = _srgb_profile()
    descriptor, name = tempfile.mkstemp(prefix=f'.{path.stem}.', suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    staged = Path(name)
    try:
        if path.suffix.lower() == '.png':
            _write_png(staged, pixels, bit_depth, icc)
        elif bit_depth == 16:
            _write_tiff16(staged, pixels, icc)
        else:
            Image.fromarray(pixels).save(staged, format='TIFF', icc_profile=icc, compression='raw')
        decoded = load_high_precision(staged)
        if (decoded.metadata['original_bit_depth'] != bit_depth
                or decoded.rgb.shape != pixels.shape
                or any(not np.array_equal(np.rint(decoded.rgb[i:i+128]*maximum), pixels[i:i+128])
                       for i in range(0, len(pixels), 128))):
            raise ValueError('Lossless output failed bit-depth/shape/pixel verification')
        with staged.open('rb') as handle:
            os.fsync(handle.fileno())
        # Hard-link publication is atomic and refuses an output created during
        # verification; unlike os.replace it cannot overwrite a racing writer.
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return {'path': str(path), 'width': values.shape[1], 'height': values.shape[0],
            'mode': 'RGB', 'bit_depth': bit_depth, 'icc_sha256': hashlib.sha256(icc).hexdigest(),
            'sha256': file_hash(path), 'reopened': True, 'lossless': True,
            'working_space': 'encoded_sRGB_float32'}

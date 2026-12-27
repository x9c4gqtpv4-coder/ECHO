"""Verified lossless PNG output for staged 8-bit batch images."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image, ImageChops

from .safety import file_hash


_MIN_PIXELS = 1024 * 1024
# Shared across simultaneous image exports. Threads start on demand.
_POOL = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1), thread_name_prefix='echo-png')


def _compress(rows, last):
    # Independent raw DEFLATE strips form one zlib stream. Each nonfinal
    # strip ends at a byte boundary and uses no history from earlier rows.
    encoder = zlib.compressobj(1, wbits=-15)
    return encoder.compress(rows) + encoder.flush(zlib.Z_FINISH if last else zlib.Z_FULL_FLUSH)


def _chunk(stream, kind, payload):
    stream.write(struct.pack('>I', len(payload)))
    stream.write(kind)
    stream.write(payload)
    stream.write(struct.pack('>I', zlib.crc32(payload, zlib.crc32(kind))))


def _parallel_png(image, stream, profile):
    width, height = image.size
    # The PNG Up filter is a reversible byte difference, including alpha.
    raw = np.frombuffer(image.tobytes(), np.uint8).reshape(height, -1)
    rows = np.empty((height, 1 + raw.shape[1]), np.uint8)
    rows[:, 0] = 2
    rows[0, 1:] = raw[0]
    np.subtract(raw[1:], raw[:-1], out=rows[1:, 1:])
    del raw

    strips = np.array_split(rows, min(6, height))
    blocks = [_POOL.submit(_compress, strip, i == len(strips) - 1)
              for i, strip in enumerate(strips)]
    stream.write(b'\x89PNG\r\n\x1a\n')
    color_type = {'L': 0, 'RGB': 2, 'RGBA': 6}[image.mode]
    _chunk(stream, b'IHDR', struct.pack('>IIBBBBB', width, height, 8, color_type, 0, 0, 0))
    if profile:
        _chunk(stream, b'iCCP', b'ICC Profile\0\0' + zlib.compress(profile))
    _chunk(stream, b'IDAT', b'\x78\x01')  # zlib header, DEFLATE, 32 KiB window
    checksum = zlib.adler32(rows)
    for block in blocks:
        _chunk(stream, b'IDAT', block.result())
    _chunk(stream, b'IDAT', struct.pack('>I', checksum))
    _chunk(stream, b'IEND', b'')


def _encode(image, stream, profile):
    if image.width * image.height >= _MIN_PIXELS:
        try:
            return _parallel_png(image, stream, profile)
        except zlib.error:
            stream.seek(0)
            stream.truncate()
    image.save(stream, format='PNG', compress_level=1, icc_profile=profile,
               transparency=None, exif=b'')


def write_png(image: Image.Image, path: Path, profile: bytes | None = None) -> str:
    """Create a new PNG, reopen and compare all channels, then hash the file."""
    if image.mode not in ('L', 'RGB', 'RGBA'):
        raise ValueError('Expected an 8-bit L, RGB or RGBA image')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('xb')
    try:
        with stream:
            _encode(image, stream, profile)
        with Image.open(path) as check:
            if (check.size != image.size or check.mode != image.mode or
                    check.info.get('icc_profile') != profile or
                    ImageChops.difference(image, check).getbbox(alpha_only=False) is not None):
                raise RuntimeError('Lossless PNG round-trip verification failed')
        return file_hash(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise

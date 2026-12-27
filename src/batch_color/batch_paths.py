"""Shared, non-destructive input selection and atomic batch publication."""
import ctypes
import os
from pathlib import Path
import platform
import re
import unicodedata

from .safety import file_hash

IMAGE_SUFFIXES = frozenset({'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'})


def _name_key(value):
    """Match the output filesystem's canonical spelling before writing anything."""
    return unicodedata.normalize('NFC', value).casefold()


def _component(value, label):
    if (not isinstance(value, str) or not value.strip() or value in {'.', '..'}
            or any(c in value for c in '/\\\x00') or any(ord(c)<32 for c in value)):
        raise ValueError(f'{label} must be a single nonempty directory name')
    return value


def _no_symlinks(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f'Symlinks are not allowed for batch paths: {path}')


def _archive_entry_roots():
    return (Path.home() / '文件总库', Path.home() / 'Downloads' / 'ECHO原图备份')


def _archive_volume():
    volume = Path('/Volumes/MacArchive')
    if not volume.is_mount():
        raise ValueError('请先连接归档硬盘 MacArchive')
    _no_symlinks(volume)
    return volume


def _resolve_input(path):
    """Resolve known read-only archive inputs, never output paths or arbitrary aliases."""
    path = Path(os.path.abspath(Path(path).expanduser()))
    links = [p for p in (path, *path.parents) if p.is_symlink()]
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'输入不可读取或归档硬盘未连接 {path.name}') from exc
    if links:
        entries = _archive_entry_roots()
        if not all(any(p.is_relative_to(root) for root in entries) for p in links):
            _no_symlinks(path)
        volume = _archive_volume().resolve(strict=True)
        if not resolved.is_relative_to(volume) or resolved.stat().st_dev != volume.stat().st_dev:
            raise ValueError('归档快捷入口必须指向已挂载的 MacArchive 文件')
        _no_symlinks(resolved)
    if not (resolved.is_file() or resolved.is_dir()):
        raise ValueError('输入必须是普通图片或文件夹')
    if getattr(resolved.stat(), 'st_flags', 0) & 0x40000000:
        raise ValueError(f'Download iCloud placeholder before processing: {path.name}')
    return resolved


def _publish_directory(staging, final):
    """Atomic directory publication with kernel-enforced no-replacement."""
    _no_symlinks(final)
    if os.name=='nt':
        # Windows rename fails when destination exists (unlike POSIX rename).
        os.rename(staging,final)
        return
    library=ctypes.CDLL(None,use_errno=True)
    source=os.fsencode(staging);destination=os.fsencode(final)
    if platform.system()=='Darwin':
        rename=library.renamex_np
        rename.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
        rename.restype=ctypes.c_int
        result=rename(source,destination,4)  # RENAME_EXCL from sys/stdio.h
    elif platform.system()=='Linux' and hasattr(library,'renameat2'):
        rename=library.renameat2
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        rename.restype=ctypes.c_int
        result=rename(-100,source,-100,destination,1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise RuntimeError('This platform lacks atomic no-replace directory publication')
    if result:
        code=ctypes.get_errno()
        raise OSError(code,os.strerror(code),str(final))


def _inputs(dataset_root, sku):
    root = _resolve_input(dataset_root)
    folder = _resolve_input(root / _component(sku, 'SKU'))
    if not folder.is_dir(): raise ValueError('SKU directory does not exist')
    entries = list(folder.iterdir())
    invalid = [p.name for p in entries if p.stem.startswith(('指定场景', '成品动作'))
               and (p.suffix.lower() not in IMAGE_SUFFIXES or not p.is_file())]
    if invalid:
        raise ValueError(f'{sku} 存在无法处理的指定图或动作文件，请先核对 ' + '、'.join(sorted(invalid)))
    images=[p for p in entries if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
    refs=[p for p in images if p.stem.startswith('指定场景')]
    targets=sorted((p for p in images if p.stem.startswith('成品动作')),
                   key=lambda p:[int(v) if v.isdigit() else v for v in re.split(r'(\d+)',p.name)])
    if len(refs)!=1 or not targets:
        raise ValueError(f'{sku} 需要一张指定场景和至少一张成品动作，当前分别为 {len(refs)}、{len(targets)} 张')
    if len(targets)>30: raise ValueError('A SKU run admits at most 30 images')
    if len({_name_key(p.stem) for p in targets})!=len(targets):
        raise ValueError('Target stems collide after output extension normalization')
    resolved = [_resolve_input(p) for p in [refs[0], *targets]]
    if not all(p.is_file() for p in resolved):
        raise ValueError('Inputs must be regular image files')
    if len({_name_key(p.stem) for p in resolved[1:]}) != len(targets):
        raise ValueError('Target stems collide after archive resolution')
    return folder, resolved[0], resolved[1:]


def _verify_inputs(hashes, *, mapper=map):
    def checked_hash(name):
        _no_symlinks(Path(name))
        return file_hash(name)

    for expected, actual in zip(hashes.values(), mapper(checked_hash, hashes), strict=True):
        if expected != actual:
            raise RuntimeError('An input changed; refusing to publish the SKU')

"""Mac terminal. One in-process job per shared reference or SKU."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import uuid

from . import __version__
from .batch_paths import IMAGE_SUFFIXES as SUFFIXES, _inputs, _name_key, _no_symlinks, _resolve_input
from .fast_batch import run_fast_batch
from .foreground import vision_kernel
from .masking import find_vision_helper

MODES = ('单张参考追色', '同一参考批量追色', 'SKU 套图', '透明抠图')
_REASONS = {
    'suspected_missing_clothing': '衣物可能不完整',
    'suspected_filled_gap': '内侧空隙可能被填实',
    'edge_missing_support': '局部轮廓证据不足',
    'edge_low_contrast': '衣物或发丝接近背景色',
    'edge_excessive_mixture': '半透明范围异常大，保留基础校色',
    'edge_direction_conflict': '不同方向识别结果不一致',
    'interior_gap_uncertain': '衣料之间的空隙仍需确认',
}


def _looks_like_sku(folder):
    return any(p.suffix.lower() in SUFFIXES and p.stem.startswith(('指定场景', '成品动作'))
               for p in folder.iterdir())


@dataclass
class Job:
    sources: list[Path]
    reference: Path | None
    output: Path
    mode: str
    person: bool
    masks: dict[Path, Path]
    notices: tuple[str, ...] = ()

    def run(self):
        if self.mode in MODES[:2] and not (vision_kernel() or find_vision_helper()):
            # Keep the existing portable single-image engine on non-Vision hosts.
            from .cli import main as cli
            print('未启用 Mac Vision，使用基础参考匹配。')
            self.output.mkdir(parents=True, exist_ok=False)
            for path in self.sources:
                args = ['match', '--input', str(path), '--reference', str(self.reference),
                        '--output', str(self.output / (path.stem + '.png')),
                        '--preview', str(self.output / (path.stem + '-comparison.jpg')),
                        '--mode', 'both' if self.person else 'background']
                for p, flag in ((path, '--background-mask'), (self.reference, '--reference-mask')):
                    if p in self.masks:
                        args.extend([flag, str(self.masks[p])])
                if cli(args) not in (0, 3):
                    raise RuntimeError(f'处理失败 {path.name}')
            return
        options = {} if self.person else {'person_strength': 0.0}
        return run_fast_batch(self.sources, self.reference, self.output, shared=self.mode == MODES[2],
                              cutout=self.mode == MODES[3], background_masks=self.masks, **options)


def build_jobs(source, reference, output, *, mode, person=True, source_mask='', reference_mask=''):
    if mode not in MODES:
        raise ValueError('请选择有效的处理方式')
    src = _resolve_input(source)
    destination = Path(output).expanduser().absolute()
    _no_symlinks(destination)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError('结果目录已经存在，请选择新目录')
    if src.is_dir() and src in destination.parents:
        raise ValueError('输出位置请选择素材目录之外')
    if mode in MODES[2:] and not (vision_kernel() or find_vision_helper()):
        raise ValueError('请启用 Mac Vision 识别')
    if mode == MODES[2]:
        if source_mask or reference_mask:
            raise ValueError('SKU 自动识别不接受外部蒙版')
        if not src.is_dir():
            raise ValueError('请选择 SKU 目录或包含各套的父目录')
        folders = [src] if _looks_like_sku(src) else []
        ignored = []
        for entry in sorted(src.iterdir()):
            if entry.name.startswith('.'):
                continue
            if entry.is_dir():
                folder = _resolve_input(entry)
                if _looks_like_sku(folder):
                    folders.append(folder)
                else:
                    ignored.append(f'跳过目录 {entry.name}，没有指定场景或成品动作命名')
            elif not folders or not entry.stem.startswith(('指定场景', '成品动作')):
                ignored.append(f'跳过文件 {entry.name}，不属于 SKU 指定场景或成品动作')
        if not folders:
            raise ValueError('没有找到包含指定场景的 SKU 文件夹')
        if len({_name_key(p.name) for p in folders}) != len(folders):
            raise ValueError('SKU 目录名冲突，请先区分后再处理')
        jobs = []
        for folder in folders:
            _, ref, targets = _inputs(folder.parent, folder.name)
            jobs.append(Job(targets, ref, destination / folder.name, mode, person, {}))
        jobs[0].notices = tuple(ignored)
        return jobs
    ref = None if mode == MODES[3] else _resolve_input(reference)
    if ref is not None and (not ref.is_file() or ref.suffix.lower() not in SUFFIXES):
        raise ValueError('请选择有效的参考图片')
    if src.is_dir() and mode != MODES[0]:
        candidates = sorted(p for p in src.iterdir() if p.is_file() and
                            p.suffix.lower() in SUFFIXES and (not ref or not p.samefile(ref)))
        sources = [_resolve_input(p) for p in candidates]
    elif src.is_file() and mode != MODES[1] and src.suffix.lower() in SUFFIXES:
        sources = [src]
    else:
        raise ValueError('请选择原图或素材文件夹')
    if not sources or len({_name_key(p.stem) for p in sources}) != len(sources):
        raise ValueError('请检查素材是否为空或有重名文件')
    masks = {}
    if reference_mask:
        if ref is None:
            raise ValueError('抠图不需要参考蒙版')
        masks[ref] = _resolve_input(reference_mask)
    if source_mask:
        sm = _resolve_input(source_mask)
        if src.is_dir() and not sm.is_dir():
            raise ValueError('批量原图蒙版应为目录，每张对应同名 PNG')
        for p in sources:
            masks[p] = _resolve_input(sm / (p.stem + '.png')) if sm.is_dir() else sm
    if any(not p.is_file() for p in masks.values()):
        raise ValueError('缺少对应的蒙版文件')
    ignored = tuple(f'跳过 {p.name}，目录不会递归处理或格式不支持'
                    for p in sorted(src.iterdir())
                    if not p.name.startswith('.') and p not in candidates and
                    (not ref or not (p.is_file() and p.samefile(ref)))) if src.is_dir() else ()
    return [Job(sources, ref, destination, mode, person, masks, ignored)]


def print_review(summary, label=''):
    """Use identical risk messages for the terminal and fast CLI."""
    for name, reasons in summary.get('edge_review', {}).items():
        print(f'{name} 需要复核边缘，' + '、'.join(_REASONS.get(k, '轮廓证据不足') for k in reasons))
    if summary.get('reference_mask', {}).get('review_reasons'):
        print('请同时检查参考图的人物轮廓。')
    for name, reasons in summary.get('color_review', {}).items():
        print(f'{name} 需要复核色彩，' + '、'.join(str(k) for k in reasons))
    if summary.get('within_person_tolerance') is False:
        print(f'{label} 人物色彩差异超限，请复核整套对照。')
    garment = summary.get('garment_calibration')
    if garment:
        state = garment.get('status', 'unverified') if isinstance(garment, dict) else str(garment)
        print(f'服装独立校准状态 {state}，未确认商品实色时仍需复核。')


def read_path(prompt,default=''):
    import shlex
    value=input(prompt).strip()
    if not value:return default
    # Terminal drag-and-drop escapes spaces; never evaluate the input as shell.
    if Path(value).expanduser().exists() or ('\\' not in value and value[0] not in "'\""):return value
    parts=shlex.split(value)
    if len(parts)!=1:raise ValueError('每次请只拖入一个文件或文件夹')
    return parts[0]


def _default_output_parent(source):
    if not source.is_relative_to(Path('/Volumes')):
        return source.parent / 'ECHO输出'
    home = Path.home()
    downloads = home / 'Downloads'
    try:
        _no_symlinks(downloads)
        local = downloads.is_dir() and downloads.stat().st_dev == home.stat().st_dev
    except ValueError:
        local = False
    parent = downloads if local else home
    for index in range(100):
        name = 'ECHO校色输出' if index == 0 else 'ECHO校色输出_本机' + (f'_{index}' if index > 1 else '')
        candidate = parent / name
        try:
            _no_symlinks(candidate)
        except ValueError:
            continue
        if not candidate.exists() or candidate.is_dir():
            return candidate
    raise ValueError('未找到本机常规输出位置，请先整理 ECHO 校色输出目录')


def main():
    print(f'\nECHO · 回响 {__version__}\n本地处理，原图不覆盖。\n')
    print('1 参考追色（单张或文件夹）\n2 SKU 套图（各自指定场景）\n3 人像抠图（透明 PNG 和蒙版）')
    choice = input('回车默认 1，或输入 2、3 选择其他方式 ').strip() or '1'
    if choice not in {'1', '2', '3'}:
        raise ValueError('请输入 1、2 或 3')
    source = read_path('拖入原图或素材文件夹，按回车 ')
    if not source:
        raise ValueError('未选择素材')
    src = _resolve_input(source)
    reference = read_path('拖入参考图片，按回车 ') if choice == '1' else ''
    default_output = _default_output_parent(src)
    if src.is_relative_to(Path('/Volumes')):
        print(f'外置盘素材默认另存本机 {default_output}，也可拖入其他输出位置。')
    parent = read_path(f'拖入输出父目录，回车默认 {default_output} ', str(default_output))
    mode = MODES[int(choice)] if choice != '1' else MODES[int(src.is_dir())]
    person = choice != '1' or input('人物和服装也随场景调整？[Y/n] ').strip().lower() != 'n'
    output = Path(parent).expanduser().absolute() / ('ECHO-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6])
    jobs = build_jobs(source, reference, output, mode=mode, person=person)
    for job in jobs:
        for notice in job.notices:
            print(notice)
    print(f'已确认 {len(jobs)} 组，共 {sum(len(job.sources) for job in jobs)} 张，原图保持不变。')
    for index, job in enumerate(jobs, 1):
        print(f'\n正在处理第 {index}/{len(jobs)} 组，共 {len(job.sources)} 张 …', flush=True)
        result = job.run()
        if result:
            print_review(result[1], job.output.name)
    print(f'\n已另存 {sum(len(job.sources) for job in jobs)} 张\n{output}\n请复核发丝和服装边缘后再交付。')


if __name__ == '__main__':
    main()

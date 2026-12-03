"""Mac terminal entry; existing CLI commands own colour and file safety."""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import uuid

from . import __version__
from .masking import find_vision_helper

MODES = ('单张参考追色', '同一参考批量追色', 'SKU 套图：各自指定场景')
SUFFIXES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def cli_command():
    return [sys.executable,'--cli'] if getattr(sys,'frozen',False) else [sys.executable,'-u','-m','batch_color']


def build_jobs(source, reference, output, *, mode, person=True, source_mask='', reference_mask=''):
    """Validate the complete job list before any output is created."""
    if mode not in MODES:
        raise ValueError('请选择有效的处理方式')
    src=Path(source).expanduser().resolve(strict=True)
    destination=Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError('结果目录已经存在，请选择新目录')
    if mode==MODES[2]:
        if not src.is_dir():raise ValueError('SKU 模式请选择套图目录或包含各套的父目录')
        folders=[src] if any(src.glob('指定场景.*')) else sorted(
            p for p in src.iterdir() if p.is_dir() and any(p.glob('指定场景.*')))
        if not folders:raise ValueError('没有找到包含指定场景的 SKU 文件夹')
        if not find_vision_helper():
            raise ValueError('原两区 SKU 流程需要 macOS Vision；请按说明启用 Mac 增强识别')
        if destination==src or src in destination.parents:
            raise ValueError('输出位置请选择素材目录之外')
        from .sku import scan_sku
        for folder in folders:scan_sku(folder.parent,folder.name)
        return [cli_command()+['sku-pilot',
                 '--dataset-root',str(p.parent),'--sku',p.name,
                 '--output-root',str(destination),'--run-name','desktop',
                 '--pipeline-mode','person-background','--mask-backend','vision'] for p in folders]
    ref=Path(reference).expanduser().resolve(strict=True)
    if not ref.is_file() or ref.suffix.lower() not in SUFFIXES:raise ValueError('请选择有效的参考图片')
    if mode==MODES[0]:
        if not src.is_file() or src.suffix.lower() not in SUFFIXES:raise ValueError('请选择原图')
        sources=[src]
    else:
        if not src.is_dir():raise ValueError('批量模式请选择原图文件夹')
        if destination==src or src in destination.parents:raise ValueError('输出位置请选择素材目录之外')
        sources=sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES and p.resolve()!=ref)
    if not sources:raise ValueError('没有可处理的图片')
    if len({p.stem.casefold() for p in sources})!=len(sources):raise ValueError('存在同名不同后缀图片，请先区分文件名')
    if ref==destination or any(p==destination for p in sources):raise ValueError('输出不能覆盖输入')
    sm=Path(source_mask).expanduser().resolve(strict=True) if source_mask else None
    rm=Path(reference_mask).expanduser().resolve(strict=True) if reference_mask else None
    if rm and not rm.is_file():raise ValueError('参考蒙版应为图片文件')
    jobs=[]
    for path in sources:
        mask=(sm/(path.stem+'.png') if sm and sm.is_dir() else sm)
        if mask and not mask.is_file():raise ValueError(f'缺少原图背景蒙版：{path.stem}.png')
        if mode==MODES[1] and sm and not sm.is_dir():raise ValueError('批量原图蒙版应为目录，每张对应同名 PNG')
        command=cli_command()+['match','--input',str(path),
                 '--reference',str(ref),'--output',str(destination/(path.stem+'.png')),
                 '--preview',str(destination/(path.stem+'-comparison.jpg')),
                 '--mode','both' if person else 'background','--mask-backend','auto']
        if mask:command+=['--background-mask',str(mask)]
        if rm:command+=['--reference-mask',str(rm)]
        jobs.append(command)
    return jobs


def read_path(prompt,default=''):
    import shlex
    value=input(prompt).strip()
    if not value:return default
    # Terminal drag-and-drop escapes spaces; never evaluate the input as shell.
    if Path(value).expanduser().exists() or ('\\' not in value and value[0] not in "'\""):return value
    parts=shlex.split(value)
    if len(parts)!=1:raise ValueError('每次请只拖入一个文件或文件夹')
    return parts[0]


def main():
    print(f'\nECHO · 回响 {__version__}\n本地校色，结果另存，不覆盖原图。\n')
    print('1 同一参考追色（单张或图片文件夹）\n2 SKU 套图（每套自己的指定场景）')
    choice=input('输入 1 或 2，回车默认 1：').strip() or '1'
    if choice not in {'1','2'}:raise ValueError('请输入 1 或 2')
    source=read_path('拖入原图 / 素材文件夹，然后回车：')
    if not source:raise ValueError('未选择素材')
    src=Path(source).expanduser().resolve(strict=True)
    reference='' if choice=='2' else read_path('拖入参考图片，然后回车：')
    parent=read_path('拖入输出父目录（直接回车存到素材旁的 ECHO输出）：',str(src.parent/'ECHO输出'))
    mode=MODES[2] if choice=='2' else (MODES[1] if src.is_dir() else MODES[0])
    person=True if choice=='2' else input('人物和服装也随场景调整？[Y/n]：').strip().lower()!='n'
    if not find_vision_helper():print('提示：当前没有 Mac Vision，单张/同参考批量将使用基础背景估计。')
    output=Path(parent).expanduser().resolve()/('ECHO-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    jobs=build_jobs(source,reference,output,mode=mode,person=person)
    output.mkdir(parents=True,exist_ok=False)
    for index,command in enumerate(jobs,1):
        print(f'\n正在处理 {index}/{len(jobs)} …',flush=True)
        code=subprocess.run(command).returncode
        if code not in (0,3):raise RuntimeError(f'处理未完成，已停止后续任务。已完成结果保存在：{output}')
    print(f'\n完成 {len(jobs)} 项。结果：{output}\n请查看对比图，复核颜色、服装和边缘后再交付。')


if __name__=='__main__':main()

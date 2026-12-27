"""Local review exports. One reference, one matte and one transform per image."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import math
import shutil
import tempfile
from time import perf_counter

from PIL import Image, ImageOps

from . import __version__
from .baseline import A0_BASELINE as POLICY
from .edge_detail import cutout_layers, refine_person_mask
from .edge_mix import EdgeMix
from .fast_png import write_png as _write
from .fast_render import apply_region_plans_fast, native_available
from .foreground import maybe_object_proposal, person_proposal, refine_opening
from .image_io import load_srgb, load_mask
from .batch_paths import _component, _name_key, _no_symlinks, _publish_directory, _verify_inputs, _resolve_input
from .set_guard import Probe, exposure_cap, plan_strengths, probe_subject
from .safety import atomic_json, file_hash
from .sku_pipeline import (
    RegionPlan, RegionStats, _pairwise_style_summary, _save_contact_sheet,
    background_style_target, choose_anchor, normalized_garment_signature, region_stats,
    region_style_distance, scene_style_target,
)
from .workflow import CANDIDATE_DIRECTORY


@dataclass
class Frame:
    path: Path
    image: Image.Image | None
    mask: Image.Image | None
    preview: Image.Image
    background: RegionStats
    person: RegionStats | None
    diagnostics: dict
    edge_mix: EdgeMix | None
    probe: Probe | None = None


def _step(image):
    return max(1, (max(image.size) + 511) // 512)


def _sample(image, matte, need_person, *, probe=False):
    step = _step(image)
    preview = image.reduce(step)
    mask = matte.reduce(step)
    # Avoid mixed colours at the boundary when estimating either target.
    bg = region_stats(preview, mask.point([255 if i <= 35 else 0 for i in range(256)]))
    person = region_stats(preview, mask.point([255 if i >= 220 else 0 for i in range(256)])) if need_person else None
    result = preview, bg, person
    return (*result, probe_subject(preview, mask)) if probe else result


def _layers(image, path, supplied, cutout, allow_object, is_ref):
    if supplied:
        return image, ImageOps.invert(load_mask(supplied, image.size)), {
            'backend': 'external_background', 'review_reasons': []}, None
    diagnostics = {}
    proposal, backend = person_proposal(image, path, diagnostics=diagnostics)
    if allow_object and proposal.getextrema()[1] < 128:
        obj = maybe_object_proposal(image, proposal)
        if obj is None:
            raise ValueError(f'无法保护主体 {path.name}，请提供可靠蒙版。本组未导出')
        proposal, backend = obj
    edge_mix = None
    original = image
    if cutout:
        (image, mask), report = cutout_layers(image, proposal)
        report['edge_rgb'] = 'limited_local_background_removal'
    else:
        if not is_ref:
            edge_mix = EdgeMix()
        mask, report = refine_person_mask(image, proposal, capture=edge_mix.capture if edge_mix else None)
    # A second projection can mistake a dark knit ridge for another slit.
    # Only inside a formerly solid patch, honour the joint colour veto.
    if bounds := diagnostics.get('opaque_gap_bounds'):
        opening = refine_opening(original, proposal, bounds)
        if opening is None:
            diagnostics.setdefault('review_reasons', []).append('suspected_filled_gap')
        else:
            mask.paste(opening, bounds)
            if cutout:
                image.paste(original.crop(bounds), bounds, opening.point([0]*255 + [255]))
            diagnostics['source_resolution_gap'] = True
    reasons = report.get('review_reasons', [])
    if is_ref and proposal.getextrema()[1] < 128:
        # Empty background references are legitimate.
        reasons = []
    report['review_reasons'] = sorted(set(reasons + diagnostics.pop('review_reasons', [])))
    report.update(diagnostics)
    report['backend'] = backend
    return image, mask, report, edge_mix


def _target(frame, reference):
    return scene_style_target(frame.person, frame.background, reference.background,
                              luminance_scale=POLICY.person_scene_luminance_scale,
                              chroma_scale=POLICY.person_scene_chroma_scale)


def _garment_measurement(standard, mask_path, image, before, after):
    """Read-only check on the same previews as the two-region statistics."""
    import numpy as np
    from .color_metrics import measure_region_pair
    target, support = standard
    mask = np.asarray(load_mask(mask_path, image.size).reduce(_step(image)), np.float32)/255
    return {key: measure_region_pair(np.asarray(photo, np.float32)/255, target, mask, support)
            for key, photo in [('before', before), ('after', after)]}


def _report_color(summary, matching):
    issues = {}
    applied = 0
    for name, data in summary['images'].items():
        notes = []
        l = data['background_exposure']
        if (abs(l['after']-l['reference']) > abs(l['before']-l['reference'])+.002
                or data['background_after'] > data['background_before']+.15):
            notes.append('背景与参考的距离增加')
        if data['render'].get('newly_clipped_percent_of_editable', 0) > .1:
            notes.append('新增高光或阴影截断')
        if matching:
            if data['render']['garment_calibration']['status'] == 'applied':
                applied += 1
            else:
                notes.append('独立服装修正已撤回，保留基础校色')
        if 'garment_check' in data:
            check = data['garment_check']
            if check['after']['status'] != 'measured' or check['before']['status'] != 'measured':
                notes.append('服装标准或蒙版缺少有效样本')
            elif check['after']['delta_e00_median'] > check['before']['delta_e00_median']+.15:
                notes.append('与服装标准的色差增加')
        if notes:
            issues[name] = notes
    if matching:
        summary['garment_calibration'] = dict(applied=applied, physical_color_verified=False,
            status=f"应用 {applied}/{summary['count']} 张")
    if summary.get('person_after', {}).get('max', 0) > summary.get('person_before', {}).get('max', 0)+.05:
        issues['整套'] = ['人物最大差异增加']
    summary['color_review'] = issues


def _check(path):
    _no_symlinks(path)
    if not path.is_file() or path.stat().st_size > 256 * 1024**2:
        raise ValueError('Expected a regular image up to 256 MiB')
    if getattr(path.stat(), 'st_flags', 0) & 0x40000000:
        raise ValueError(f'请先从 iCloud 下载原图 {path.name}')
    with Image.open(path) as im:
        if min(im.size) < 3 or im.width * im.height > 32_000_000:
            raise ValueError('Expected 3×3 through 32 MP')
        return im.width * im.height


def run_fast_batch(paths, reference, output, *, shared=False, cutout=False,
                   background_masks=None, run_name='desktop',
                   background_strength=POLICY.background_strength,
                   person_strength=POLICY.person_strength,
                   tolerance=POLICY.set_color_tolerance, garment_check=None, garment_match=None):
    """Publish a new folder only after the entire group has been verified.

    With shared=True one scene-adjusted person target is used across the SKU.
    Loose files retain their own person colours. A missing reference is valid
    only for an explicit transparent cutout.
    """
    start = perf_counter()
    _component(run_name, 'run name')
    if (not all(math.isfinite(x) and 0 <= x <= 1 for x in (background_strength, person_strength))
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError('Invalid strength or tolerance')
    if cutout != (reference is None) or (shared and cutout):
        raise ValueError('Check reference and cutout mode')
    if garment_match is not None and (garment_check is not None or not shared or not person_strength):
        raise ValueError('服装校准需单独启用，且必须允许人物调整')
    final = Path(output).absolute()
    _no_symlinks(final)
    if final.exists():
        raise FileExistsError('结果目录已存在，请选择新目录')
    sources = [Path(p).absolute() for p in paths]
    stems = {_name_key(p.stem) for p in sources}
    if not sources or len(sources) != len(stems):
        raise ValueError('需要原图，且文件名不能重复')
    ref = Path(reference).absolute() if reference else None
    items = ([ref] if ref else []) + sources
    masks = {Path(k).absolute(): Path(v).absolute() for k, v in (background_masks or {}).items()}
    if masks.keys() - set(items):
        raise ValueError('Mask does not match any input')
    if shared and any(final.resolve().is_relative_to(p.parent.resolve()) for p in items):
        raise ValueError('请将结果放在源 SKU 目录外')
    verification = {}
    if garment_check is not None or garment_match is not None:
        if not shared or cutout:
            raise ValueError('Garment checks require an SKU')
        folder = _resolve_input(garment_match if garment_match is not None else garment_check)
        standard_path = folder / '标准.png'
        verification = {p: folder/'蒙版'/(p.stem+'.png') for p in [standard_path, *sources]}
        if '标准' in stems or len(set(verification.values())) != 1+len(sources):
            raise ValueError('Standard and source mask names must be distinct')
    sizes = {p: _check(p) for p in dict.fromkeys([*items, *masks.values(), *verification, *verification.values()])}
    # Only a shared target requires a second phase. Retain up to 512 MB of
    # RGB + alpha for those groups, enough for seven 3600 x 4800 frames.
    needs_anchor = bool(shared and person_strength)
    remaining = 128_000_000
    keep = set()
    if needs_anchor:
        for p in sources:
            if sizes[p] <= remaining:
                keep.add(p)
                remaining -= sizes[p]
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=final.parent, prefix='.echo-'))

    def analyze(index):
        path = items[index]
        is_ref = index == 0 and ref is not None
        t0 = perf_counter()
        image, info = load_srgb(path)
        t1 = perf_counter()
        profile = image.info['icc_profile']
        protect = not is_ref and (cutout or not person_strength)
        image, matte, data, edge_mix = _layers(image, path, masks.get(path), cutout, protect, is_ref)
        t2 = perf_counter()
        data.update(size=list(image.size), warnings=list(info.warnings),
                    load_seconds=round(t1-t0, 4), mask_seconds=round(t2-t1, 4))
        if not is_ref and path not in masks:
            # A single bright false detection cannot authorize a whole-frame edit.
            small = matte.reduce(max(1, (max(matte.size)+255)//256))
            if sum(small.histogram()[200:])*200 < small.width*small.height:
                raise ValueError(f'无法保护主体 {path.name}，本组未导出')
        elif cutout and matte.getextrema()[1] < 128:
            raise ValueError(f'抠图蒙版中没有可保留的主体 {path.name}')
        if not is_ref:
            matte_path = staging / '蒙版' / path.stem / 'person.png'
            data['matte_sha256'] = _write(matte, matte_path)
        if cutout:
            image.paste((0, 0, 0), mask=matte.point([255]+[0]*255))
            image.putalpha(matte)
            data['output_sha256'] = _write(image, staging / '透明抠图' / (path.stem + '.png'),
                                           profile)
            return data
        if needs_anchor and not is_ref:
            preview, bg, person, probe = _sample(image, matte, True, probe=True)
        else:
            preview, bg, person = _sample(image, matte, not is_ref and person_strength > 0)
            probe = None
        retained = not is_ref and (not needs_anchor or path in keep)
        return Frame(path, image if retained else None, matte if retained else None,
                     preview, bg, person, data, edge_mix, probe)

    def render(frame, scene, target=None, strength=person_strength):
        image = frame.image if frame.image is not None else load_srgb(frame.path)[0]
        matte = frame.mask
        if matte is None:
            mask_path = staging / '蒙版' / frame.path.stem / 'person.png'
            if file_hash(mask_path) != frame.diagnostics['matte_sha256']:
                raise RuntimeError('Staged matte changed')
            matte = load_mask(mask_path, image.size)
        frame.image = frame.mask = None
        bg_target = background_style_target(frame.background, scene.background)
        # Tone protection must not turn off a valid chromatic adjustment.
        light_cap = exposure_cap(frame.background, bg_target, background_strength)
        plans = [RegionPlan('background', ImageOps.invert(matte), frame.background,
                            bg_target, background_strength, light_cap, POLICY.background_chroma_cap)]
        if person_strength:
            plans.append(RegionPlan('person', matte, frame.person, target or _target(frame, scene),
                                    strength, POLICY.person_luminance_cap, POLICY.person_chroma_cap))
        t0 = perf_counter()
        if garment_match is not None:
            from .garment_match import render_garment
            corrected, report = render_garment(image, plans, frame.edge_mix,
                                                verification[frame.path], standard, person_strength)
        else:
            corrected, report = apply_region_plans_fast(image, plans, edge_mix=frame.edge_mix)
        frame.edge_mix = None
        frame.diagnostics['review_reasons'].extend(report.get('edge_mix', {}).get('review_reasons', []))
        t1 = perf_counter()
        out = staging / CANDIDATE_DIRECTORY / (frame.path.stem + '.png')
        digest = _write(corrected, out, image.info['icc_profile'])
        t2 = perf_counter()
        preview, bg, person = _sample(corrected, matte, bool(person_strength))
        data = frame.diagnostics
        data['person_strength_applied'] = strength
        data['background_exposure'] = dict(
            metric='OKLab_L_median', requested=background_strength, luminance_cap=light_cap,
            before=frame.background.l_quantiles[3], after=bg.l_quantiles[3],
            reference=scene.background.l_quantiles[3])
        if verification:
            data['garment_check'] = _garment_measurement(
                standard, verification[frame.path], image, frame.preview, preview)
        data.update(output_sha256=digest, render=report, render_seconds=round(t1-t0, 4),
                    export_seconds=round(t2-t1, 4),
                    background_before=region_style_distance(frame.background, scene.background),
                    background_after=region_style_distance(bg, scene.background))
        return preview, person

    def process_one(index):
        frame = analyze(index)
        return frame, render(frame, reference_job.result())

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            hashes = dict(zip(sizes, pool.map(file_hash, sizes)))
            split = None
            summary = dict(version=__version__, run=run_name, status='review', accepted=False,
                           physical_alpha_verified=False, count=len(sources),
                           source_sha256={p.name: hashes[p] for p in sources},
                           mask_input_sha256={p.name: hashes[m] for p, m in masks.items()})
            if verification:
                import numpy as np
                sample, _info = load_srgb(standard_path)
                step = _step(sample)
                support = load_mask(verification[standard_path], sample.size).reduce(step)
                standard = np.asarray(sample.reduce(step), np.float32)/255, np.asarray(support, np.float32)/255
                del sample
                summary['garment_evidence'] = dict(
                    standard_sha256=hashes[standard_path], scope='caller_supplied_same_style_masks_preview_512',
                    masks_sha256={p.name: hashes[m] for p, m in verification.items()})
            if cutout:
                frames = list(pool.map(analyze, range(len(items))))
                summary.update(pipeline='person-cutout', images=dict(zip([p.name for p in sources], frames)))
            else:
                target = None
                if needs_anchor:
                    scene, *frames = pool.map(analyze, range(len(items)))
                    split = perf_counter()
                    index, _ = choose_anchor([dict(path=f.path.name,
                        garment_signature=normalized_garment_signature(f.person, f.background)) for f in frames])
                    target = _target(frames[index], scene)
                    summary['anchor'] = frames[index].path.name
                    strengths, summary['subject_guard'] = plan_strengths(
                        [f.person for f in frames], [f.probe for f in frames], target, person_strength)
                    results = list(pool.map(lambda f, s: render(f, scene, target, s), frames, strengths))
                else:
                    # Submit the reference first so no worker waits for a queued dependency.
                    reference_job = pool.submit(analyze, 0)
                    frames, results = zip(*pool.map(process_one, range(1, len(items))))
                    scene = reference_job.result()
                rows = [(f'{i:02d}', f.preview, r[0])
                        for i, (f, r) in enumerate(zip(frames, results), 1)]
                # Bound the JPEG dimensions and peak preview memory to one SKU-sized page.
                for start_row in range(0, len(rows), 30):
                    suffix = f'-{start_row // 30 + 1:03d}' if len(rows) > 30 else ''
                    _save_contact_sheet(rows[start_row:start_row+30], scene.preview,
                                        staging / f'整套对照{suffix}.jpg')
                summary.update(pipeline='fast-two-region', shared_person_target=bool(target),
                               consistency_scope='whole_person' if target else None,
                               garment_color_verified=False,
                               native_render_available=native_available(), reference=ref.name,
                               reference_sha256=hashes[ref], reference_mask=scene.diagnostics,
                               images={f.path.name: f.diagnostics for f in frames})
                if target and len(frames) > 1:
                    before = _pairwise_style_summary([f.person for f in frames])
                    after = _pairwise_style_summary([r[1] for r in results])
                    summary.update(person_before=before, person_after=after,
                                   set_tolerance=tolerance, within_person_tolerance=after['max'] <= tolerance)
                elif target:
                    summary.update(set_tolerance=tolerance, within_person_tolerance=None)
                _report_color(summary, garment_match is not None)
            _verify_inputs(hashes, mapper=pool.map)
        summary['edge_review'] = {name: data['review_reasons'] for name, data in summary['images'].items()
                                  if data['review_reasons']}
        summary.update(analyze_seconds=round(split-start, 4) if split else None,
                       elapsed_seconds=round(perf_counter()-start, 4))
        atomic_json(staging / 'summary.json', summary)
        _publish_directory(staging, final)
        return final, summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)

"""Experimental SKU candidates: frozen two-region policy plus bounded skin.

Detailed perception supplies measurements, not independent automatic recolouring
of every body part. A same-SKU face anchor is an unconfirmed visual candidate.
The unrelated scene model never supplies a physical skin target. All output is
new, versioned, private review material; no automatic approval or input writes.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import ctypes
import gc
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

from .baseline import A0_BASELINE, A0_EXPECTED_CODE_FINGERPRINT
from .color_metrics import measure_region_pair
from .image_io_high_precision import load_high_precision, save_high_precision
from .perception_v2 import analyze_regions
from .renderer_v2 import FloatRegionPlan, checked_mask, float_region_stats, render_base
from .runtime import a0_code_fingerprint, runtime_identity
from .pose import find_pose_helper
from .safety import atomic_json, file_hash, payload_hash
from .skin_calibration import fit_skin_residual, apply_skin_residual, split_sampling_mask
from .sku_pipeline import (
    choose_anchor, normalized_garment_signature, background_style_target,
    scene_style_target, region_style_distance,
)

PARTS = ('face_skin', 'forehead', 'left_cheek', 'right_cheek', 'neck', 'arms', 'hands')
MASKS = ('person', 'background', 'skin', 'garment', 'hair', 'accessories',
         'body_skin', 'unknown_person', 'protected_features', *PARTS)
POLICIES = ('observe', 'same_sku_candidate')


def _component(value, label):
    if (not isinstance(value, str) or not value.strip() or value in {'.', '..'}
            or any(c in value for c in '/\\\x00') or any(ord(c)<32 for c in value)):
        raise ValueError(f'{label} must be a single nonempty directory name')
    return value


def _no_symlinks(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f'Symlinks are not allowed for precision run paths: {path}')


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
    root=Path(dataset_root).absolute(); _no_symlinks(root);root=root.resolve()
    folder=root/_component(sku, 'SKU'); _no_symlinks(folder)
    if not folder.is_dir(): raise ValueError('SKU directory does not exist')
    images=[p for p in folder.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff'}]
    refs=[p for p in images if p.stem.startswith('指定场景')]
    targets=sorted((p for p in images if p.stem.startswith('成品动作')),
                   key=lambda p:[int(v) if v.isdigit() else v for v in re.split(r'(\d+)',p.name)])
    if len(refs)!=1 or not targets: raise ValueError('Need exactly one 指定场景 image and at least one 成品动作 image')
    if len(targets)>30: raise ValueError('A precision SKU run admits at most 30 images')
    if len({p.stem.casefold() for p in targets})!=len(targets):
        raise ValueError('Target stems collide after output extension normalization')
    for p in [refs[0],*targets]:
        _no_symlinks(p)
        if not p.is_file(): raise ValueError('Inputs must be regular image files')
        if getattr(p.stat(),'st_flags',0)&0x40000000:
            raise ValueError(f'Download iCloud placeholder before processing: {p.name}')
    return folder,refs[0],targets


def _verify_inputs(hashes):
    for name,digest in hashes.items():
        _no_symlinks(Path(name))
        if file_hash(name)!=digest: raise RuntimeError('An input changed; refusing to publish the SKU')


def _proxy(rgb, edge):
    h,w=rgb.shape[:2];scale=min(1.,edge/max(h,w));size=(max(2,round(w*scale)),max(2,round(h*scale)))
    if size==(w,h):return rgb.copy()
    # Area averages cannot invent the overshoot extrema of a sharpening kernel.
    return np.clip(np.stack([np.asarray(Image.fromarray(rgb[...,i]).resize(size,Image.Resampling.BOX))
                            for i in range(3)],axis=-1),0,1).astype(np.float32)


def _mask_proxy(mask, shape):
    return np.asarray(Image.fromarray(mask).resize((shape[1],shape[0]),Image.Resampling.NEAREST),np.float32)


def _u8(rgb):
    return Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype(np.uint8))


def _perceive(rgb,path,destination,analysis_edge):
    result=analyze_regions(_u8(rgb),image_path=path,max_edge=min(analysis_edge,1536))
    if result.diagnostics.get('quality_status')=='blocked':raise ValueError(f'Perception blocked: {path.name}')
    if not set(MASKS).issubset(result.masks):raise ValueError('Incomplete perception result')
    masks={k:checked_mask(result.masks[k],rgb.shape[:2]) for k in MASKS}
    if not np.allclose(masks['person']+masks['background'],1,atol=1e-6):
        raise ValueError('Person/background coverage is not complementary')
    # A run-local, hash-bound cache avoids inference during the render pass.
    # Quantized alpha is 16-bit; image pixels never pass through this cache.
    destination.mkdir(parents=True,exist_ok=False)
    encoded={k:np.rint(m*65535).astype(np.uint16) for k,m in masks.items()}
    np.savez_compressed(destination/'regions.npz',**encoded)
    binding={'schema':1,'input_sha256':file_hash(path),'shape':list(rgb.shape[:2]),
             'archive_sha256':file_hash(destination/'regions.npz'),
             'diagnostics':result.diagnostics,'cache_scope':'this_versioned_run_only',
             'mask_precision_bits':16}
    atomic_json(destination/'binding.json',binding)
    # Immediately use the exact serialized coverage for stats and rendering.
    masks={k:a.astype(np.float32)/65535 for k,a in encoded.items()}
    masks['background']=1-masks['person']
    return masks,binding


def _read_masks(destination,input_hash,shape):
    binding=json.loads((destination/'binding.json').read_text())
    if (binding['input_sha256']!=input_hash or binding['shape']!=list(shape)
            or binding['archive_sha256']!=file_hash(destination/'regions.npz')):
        raise ValueError('Mask cache identity mismatch')
    with np.load(destination/'regions.npz',allow_pickle=False) as z:
        if set(z.files)!=set(MASKS):raise ValueError('Unexpected cached masks')
        masks={}
        for name in MASKS:
            a=z[name]
            if a.dtype!=np.uint16 or a.shape!=tuple(shape):raise ValueError('Malformed cached mask')
            masks[name]=a.astype(np.float32)/65535
    masks['background']=1-masks['person']
    return masks


def _base(rgb,masks,record,reference_bg,person_target):
    a=A0_BASELINE
    return render_base(rgb,[
        FloatRegionPlan('background',masks['background'],record['background_stats'],
                        background_style_target(record['background_stats'],reference_bg),
                        a.background_strength,a.background_luminance_cap,a.background_chroma_cap),
        FloatRegionPlan('whole_person_including_garment',masks['person'],record['person_stats'],person_target,
                        a.person_strength,a.person_luminance_cap,a.person_chroma_cap)])


def _measure_parts(rgb,anchor,masks,anchor_masks,*,validation=True):
    return {k:measure_region_pair(rgb,anchor,split_sampling_mask(masks[k],validation=validation),
                    split_sampling_mask(anchor_masks[k],validation=validation),max_samples=8000) for k in PARTS}


def _skin_trial(base,anchor,masks,anchor_masks,plan):
    """Choose one uniform strength on fit samples; holdout is not consulted."""
    if plan['target_policy']=='observe' or not np.any(plan['delta_ab']):
        return apply_skin_residual(base,masks['skin'],plan,protected_mask=masks['protected_features'])
    before=_measure_parts(base,anchor,masks,anchor_masks,validation=False)
    attempts=[]
    for strength in (.65,.35,.15,.05):
        trial,report=apply_skin_residual(base,masks['skin'],plan,
                                       protected_mask=masks['protected_features'],strength=strength)
        reason=report['reason']
        if report['applied']:
            after=_measure_parts(trial,anchor,masks,anchor_masks,validation=False)
            reason=_residual_gate(before,after)
            if reason is None and after['face_skin']['delta_e00_median']>=before['face_skin']['delta_e00_median']:
                reason='no_face_fit_improvement'
        attempts.append({'strength':strength,'rejection':reason})
        if report['applied'] and reason is None:
            report['strength_selection']={'partition':'even_fit_only','attempts':attempts}
            return trial,report
    unchanged,report=apply_skin_residual(base,masks['skin'],plan,
                                       protected_mask=masks['protected_features'],strength=0)
    report.update(withdrawal_reason='no_safe_improving_fit_strength',
                  strength_selection={'partition':'even_fit_only','attempts':attempts})
    return unchanged,report


def _residual_gate(before,after):
    # Engineering no-regression tolerances, not perceptual acceptance claims.
    # Whole-face aggregation must not hide a measured cheek/neck/arm regression.
    for name in PARTS:
        s,t=before[name],after[name]
        label='face' if name=='face_skin' else name
        if name=='face_skin' and (s['status']!='measured' or t['status']!='measured'):
            return 'face_holdout_unmeasurable'
        if s['status']=='measured' and t['status']!='measured':
            return label+'_holdout_became_unmeasurable'
        for item in (s,t):
            if item['status']!='measured':continue
            for metric in ('delta_e00_median','delta_e00_p90'):
                value=item.get(metric)
                if (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating))
                        or not np.isfinite(value) or value<0):
                    return label+'_holdout_invalid_metrics'
        if s['status']!=t['status'] or s['status']!='measured':continue
        median_tolerance,p90_tolerance=(.05,.10) if name=='face_skin' else (.20,.30)
        if (t['delta_e00_median']>s['delta_e00_median']+median_tolerance
                or t['delta_e00_p90']>s['delta_e00_p90']+p90_tolerance):
            return label+'_holdout_worsened'
    return None


def _artifact_diagnostics(source,base,output,skin,protected):
    # Probe at a bounded preview scale; this is a warning, not a proof of edges.
    delta=output-base
    jumps=np.concatenate([np.max(np.abs(np.diff(delta,axis=0)),axis=-1).ravel(),
                          np.max(np.abs(np.diff(delta,axis=1)),axis=-1).ravel()])
    return {'scope':'analysis_proxy_not_native_edge_ground_truth',
            'skin_residual_step_max_rgb':float(jumps.max(initial=0)),
            'skin_residual_step_p99_rgb':float(np.quantile(jumps,.99)),
            'protected_residual_changed_pixels':int(np.count_nonzero(np.any(output[protected>=1]!=base[protected>=1],axis=-1))),
            'outside_skin_residual_changed_pixels':int(np.count_nonzero(np.any(output[skin==0]!=base[skin==0],axis=-1))),
            'texture_processing':'none; no blur/sharpen/denoise/resize of final pixels'}


def _bbox(mask):
    y,x=np.nonzero(mask>.5)
    if not len(x):return None
    h,w=mask.shape;pad=.015
    l=max(0,x.min()/w-pad);t=max(0,y.min()/h-pad)
    r=min(1,(x.max()+1)/w+pad);b=min(1,(y.max()+1)/h+pad)
    return [l,t,r-l,b-t]


def run_precision_sku(*,dataset_root,sku,output_root,run_name,skin_policy='observe',
                      analysis_edge=1200,progress=None):
    """Run a complete SKU; return its summary. Quality always awaits review."""
    if skin_policy not in POLICIES:raise ValueError('Use observe or explicit same_sku_candidate')
    if type(analysis_edge)is not int or not 256<=analysis_edge<=1536:raise ValueError('analysis_edge must be 256..1536')
    folder,reference,targets=_inputs(dataset_root,sku)
    output_root=Path(output_root).absolute();_no_symlinks(output_root);output_root=output_root.resolve()
    final=output_root/_component(run_name,'run_name')/sku;_no_symlinks(final)
    if final.exists():raise FileExistsError(f'Refusing existing output: {final}')
    if final==folder or folder in final.parents:raise ValueError('Output must be outside the source SKU')
    hashes={str(p):file_hash(p) for p in [reference,*targets]}
    final.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();identity=runtime_identity()
    dependencies={}
    for name in ('scipy','mediapipe','pymatting','opencv-python'):
        try:dependencies[name]=metadata.version(name)
        except metadata.PackageNotFoundError:dependencies[name]=None
    pose_helper=find_pose_helper()
    identity['precision_runtime']={'dependencies':dependencies,
        'pose_helper_sha256':file_hash(pose_helper) if pose_helper else None,
        'perception_model_identity':'bound in each mask binding diagnostics'}
    identity.pop('identity_sha256',None);identity['identity_sha256']=payload_hash(identity)
    emit=progress or (lambda text:None)
    staging=Path(tempfile.mkdtemp(prefix='.'+sku+'-',dir=final.parent))
    try:
        for name in ('candidates','base_comparison','reports','masks','previews'):(staging/name).mkdir()
        atomic_json(staging/'input-manifest.json',{'schema':1,'sku':sku,'reference':str(reference),
                    'targets':[str(p) for p in targets],'hashes':hashes})
        atomic_json(staging/'run-identity.json',identity)
        emit('Analyse scene reference')
        ref=load_high_precision(reference);ref_masks,ref_binding=_perceive(ref.rgb,reference,staging/'masks'/'reference',analysis_edge)
        ref_bg=float_region_stats(ref.rgb,ref_masks['background'])
        del ref,ref_masks;gc.collect()
        records=[]
        for i,path in enumerate(targets):
            emit(f'Analyse {i+1}/{len(targets)}: {path.name}')
            source=load_high_precision(path)
            maskdir=staging/'masks'/path.stem
            masks,binding=_perceive(source.rgb,path,maskdir,analysis_edge)
            bg=float_region_stats(source.rgb,masks['background']);person=float_region_stats(source.rgb,masks['person'])
            proxy=_proxy(source.rgb,analysis_edge)
            mp={k:_mask_proxy(m,proxy.shape) for k,m in masks.items() if k in PARTS}
            record={'path':str(path),'name':path.name,'stem':path.stem,'metadata':source.metadata,
                    'shape':list(source.rgb.shape[:2]),'background_stats':bg,'person_stats':person,
                    'garment_signature':normalized_garment_signature(person,bg),
                    'face_samples':int(np.count_nonzero(mp['face_skin']>=.99)),
                    'perception':binding['diagnostics'],
                    'preview_regions':{k:box for k in ('face_skin','neck','hands') if (box:=_bbox(mp[k]))}}
            records.append(record)
            del source,masks,proxy,mp;gc.collect();_verify_inputs(hashes)
        anchor_index,ranking=choose_anchor(records);anchor_record=records[anchor_index]
        ranking=[{k.replace('garment_','person_'):v for k,v in item.items()} for item in ranking]
        person_target=scene_style_target(anchor_record['person_stats'],anchor_record['background_stats'],ref_bg,
                        luminance_scale=A0_BASELINE.person_scene_luminance_scale,
                        chroma_scale=A0_BASELINE.person_scene_chroma_scale)
        valid_faces=[i for i,r in enumerate(records) if r['face_samples']>=128]
        skin_index=anchor_index if anchor_index in valid_faces else (max(valid_faces,key=lambda i:records[i]['face_samples']) if valid_faces else anchor_index)
        skin_anchor=records[skin_index]
        emit('Build shared scene/person target and unconfirmed skin candidate')
        anchor=load_high_precision(skin_anchor['path'])
        am=_read_masks(staging/'masks'/skin_anchor['stem'],hashes[skin_anchor['path']],skin_anchor['shape'])
        anchor_base,_=_base(anchor.rgb,am,skin_anchor,ref_bg,person_target)
        anchor_proxy=_proxy(anchor_base,analysis_edge)
        anchor_masks={k:_mask_proxy(am[k],anchor_proxy.shape) for k in PARTS}
        del anchor,am,anchor_base;gc.collect()
        plan={'schema':'echo-sku-precision-v1','skin_policy':skin_policy,
              'reference_role':'scene_background_style_only_not_skin_truth',
              'person_anchor':anchor_record['name'],'skin_anchor':skin_anchor['name'],
              'skin_anchor_status':'unconfirmed_same_sku_visual_candidate','same_subject_verified':False,
              'frozen_a0_code_unchanged':a0_code_fingerprint()==A0_EXPECTED_CODE_FINGERPRINT,
              'base_formula':A0_BASELINE.as_dict(),'person_target':asdict(person_target),
              'reference_background':asdict(ref_bg),'anchor_ranking':ranking,
              'rendering':'float_base_then_bounded_residual_no_intermediate_image_encoding',
              'measurement_grid':f'float_area_average_proxy_max_{analysis_edge}',
              'skin_strength_selection':'even_fit_only; fixed descending .65/.35/.15/.05; one odd validation',
              'holdout':'16px checkerboard odd tiles; same image, not independent capture',
              'mask_review_status':'unreviewed_candidates','accepted':False}
        atomic_json(staging/'execution-plan.json',plan)
        items=[];previews=[]
        for i,record in enumerate(records):
            path=Path(record['path']);emit(f'Render {i+1}/{len(records)}: {path.name}')
            source=load_high_precision(path)
            masks=_read_masks(staging/'masks'/record['stem'],hashes[str(path)],record['shape'])
            original_proxy=_proxy(source.rgb,analysis_edge)
            base,base_report=_base(source.rgb,masks,record,ref_bg,person_target)
            bp=_proxy(base,analysis_edge)
            mp={k:_mask_proxy(m,bp.shape) for k,m in masks.items()}
            skin_plan=fit_skin_residual(bp,anchor_proxy,mp['face_skin'],anchor_masks['face_skin'],target_policy=skin_policy)
            trial,trial_report=_skin_trial(bp,anchor_proxy,mp,anchor_masks,skin_plan)
            before_parts=_measure_parts(original_proxy,anchor_proxy,mp,anchor_masks)
            base_parts=_measure_parts(bp,anchor_proxy,mp,anchor_masks)
            trial_parts=_measure_parts(trial,anchor_proxy,mp,anchor_masks)
            gate=_residual_gate(base_parts,trial_parts)
            if gate or not trial_report['applied']:
                corrected=base;skin_report={**trial_report,'applied':False,
                    'withdrawal_reason':gate or trial_report.get('withdrawal_reason')}
            else:
                corrected,skin_report=apply_skin_residual(base,masks['skin'],skin_plan,
                    protected_mask=masks['protected_features'],strength=trial_report['strength'])
                skin_report['strength_selection']=trial_report.get('strength_selection')
                if not skin_report['applied']:
                    skin_report['withdrawal_reason']=skin_report['reason']
            cp=_proxy(corrected,analysis_edge)
            final_parts=_measure_parts(cp,anchor_proxy,mp,anchor_masks)
            final_gate=_residual_gate(base_parts,final_parts) if skin_report['applied'] else None
            if final_gate:
                corrected=base;cp=bp;final_parts=base_parts
                skin_report.update(applied=False,withdrawal_reason='native_render_'+final_gate)
            artifact=_artifact_diagnostics(original_proxy,bp,cp,mp['skin'],mp['protected_features'])
            flags=list(record['perception'].get('warnings',[]))
            if base_report['gamut_clipped_fraction']>.002:flags.append('base_gamut_clipping_requires_review')
            if final_parts['face_skin']['status']!='measured':flags.append('face_not_measurable')
            if artifact['skin_residual_step_max_rgb']>.035:flags.append('skin_transition_requires_review')
            if skin_report.get('withdrawal_reason'):flags.append('skin_residual_withdrawn')
            # Hard invariants, independent of the proxy metric.
            protected=masks['protected_features']>=1;outside=masks['skin']==0
            changed=np.any(corrected!=base,axis=-1)
            if np.any(changed&(protected|outside)):raise RuntimeError('Local skin residual changed protected/outside pixels')
            native_protection={'protected_residual_changed_pixels':0,'outside_skin_residual_changed_pixels':0,
                               'comparison':'final_vs_base_at_native_resolution'}
            candidate=staging/'candidates'/(path.stem+'.png')
            verification=save_high_precision(corrected,candidate)
            verification['path']=candidate.relative_to(staging).as_posix()
            base_path=staging/'base_comparison'/(path.stem+'.png')
            base_verification=save_high_precision(base,base_path)
            base_verification['path']=base_path.relative_to(staging).as_posix()
            report={'schema':1,'input':str(path),'input_sha256':hashes[str(path)],
                    'output':candidate.relative_to(staging).as_posix(),'status':'candidate','accepted':False,
                    'quality_status':'limited' if flags else 'review','automatic_flags':flags,
                    'input_metadata':record['metadata'],'perception':record['perception'],
                    'skin_plan':skin_plan,'skin_render':skin_report,'base_render':base_report,
                    'skin_measurements':{'before':before_parts,'base':base_parts,'final':final_parts},
                    'measurement_limit':'unconfirmed_same_SKU_luminance_rank_bins_not_physical_skin_accuracy',
                    'artifact_diagnostics':artifact,'native_protection':native_protection,
                    'export_verification':verification,'base_export_verification':base_verification,
                    'base_is_frozen_a0_output':False,'baseline_reason':'same bounded formula; new stats/masks/float path',
                    'background_style_distance':{'before':region_style_distance(record['background_stats'],ref_bg),
                          'after':region_style_distance(float_region_stats(corrected,masks['background']),ref_bg)}}
            atomic_json(staging/'reports'/(path.stem+'.json'),report);items.append(report)
            del source,masks,base,corrected,changed,protected,outside;gc.collect()
            from .precision_preview import create_image_previews
            previews.append(create_image_previews(path,candidate,reference,staging/'previews',
                             base=base_path,regions=record['preview_regions'],label=path.stem))
            _verify_inputs(hashes)
        from .precision_preview import build_gallery
        gallery=build_gallery(previews,staging/'previews',title=f'ECHO · {sku} · 待确认测试')
        summary={'schema':'echo-sku-precision-v1','sku':sku,'run_name':run_name,
                 'output_directory':str(final),'count':len(items),'status':'candidate','accepted':False,
                 'execution_status':'completed','quality_status':'limited' if any(i['automatic_flags'] for i in items) else 'review',
                 'human_review_required':True,'skin_policy':skin_policy,'skin_anchor':skin_anchor['name'],
                 'skin_residual_applied_count':sum(i['skin_render']['applied'] for i in items),
                 'input_hashes_unchanged':True,'frozen_a0_code_unchanged':plan['frozen_a0_code_unchanged'],
                 'run_identity_sha256':identity['identity_sha256'],
                 'execution_plan_sha256':file_hash(staging/'execution-plan.json'),
                 'duration_seconds':round(time.monotonic()-started,3),
                 'created_at':datetime.now(timezone.utc).isoformat(),
                 'items':[{'input':i['input'],'output':i['output'],'quality_status':i['quality_status'],
                          'skin_residual_applied':i['skin_render']['applied'],'flags':i['automatic_flags']} for i in items],
                 'limitations':['unreviewed_semantic_masks','no_physical_skin_ground_truth',
                                'not_an_outdoor_benchmark','no_new_deep_matting_model_validation']}
        artifacts={p.relative_to(staging).as_posix():file_hash(p) for p in staging.rglob('*') if p.is_file()}
        summary['artifact_hashes']=artifacts
        atomic_json(staging/'summary.json',summary);_verify_inputs(hashes)
        _no_symlinks(final)
        if final.exists():raise FileExistsError('Output appeared during processing')
        _publish_directory(staging,final)
        emit(f'Completed {len(items)} review candidates: {final}')
        return summary
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise

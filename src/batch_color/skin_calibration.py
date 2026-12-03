"""Small, explicitly selected skin residual candidates, never skin truth.

The normal mode only measures. A same-SKU candidate target is permitted solely
for review previews; it is labelled unconfirmed and must not become approved.
An unrelated scene person's skin cannot authorize a residual.
"""
from __future__ import annotations
from numbers import Real
import numpy as np
from .color import srgb_to_oklab, oklab_to_srgb
from .renderer_v2 import checked_rgb, checked_mask


def split_sampling_mask(mask, *, validation=False):
    m=np.asarray(mask)
    if m.ndim!=2 or min(m.shape)<1 or m.size>32_000_000:
        raise ValueError('Sampling mask must be a nonempty 2D mask within 32 megapixels')
    if type(validation)is not bool:
        raise ValueError('Sampling partition selector must be boolean')
    # Validate the whole mask before dropping the held-out partition. Otherwise
    # invalid values in that partition disappear and bypass input validation.
    m=checked_mask(m,m.shape)
    y,x=np.ogrid[:m.shape[0],:m.shape[1]]
    partition=((x//16+y//16)%2)==int(validation)
    return np.where(partition,m,0).astype(np.float32)


def _bounded_real(value,upper,message):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
        raise ValueError(message)
    if not np.isfinite(value) or not 0<=value<=upper:
        raise ValueError(message)
    return float(value)


def _target_policy(value):
    if not isinstance(value,str) or value not in {'observe','same_sku_candidate','confirmed_same_subject'}:
        raise ValueError('Skin target must be an explicit same-SKU candidate or confirmed same-subject anchor')
    return value


def _samples(rgb,mask):
    rgb=checked_rgb(rgb);mask=checked_mask(mask,rgb.shape[:2])
    selected=mask>=.99
    # Bounded sample selection, no full RGB or Lab copies for the fitting path.
    count=int(selected.sum())
    if not count:return np.empty((0,3),np.float32)
    ranks=np.linspace(0,count-1,min(count,20000),dtype=np.int64)
    seen=0;indices=[]
    for start in range(0,selected.size,131072):
        local=np.flatnonzero(selected.ravel()[start:start+131072])
        lo,hi=np.searchsorted(ranks,[seen,seen+len(local)])
        if hi>lo:indices.append(local[ranks[lo:hi]-seen]+start)
        seen+=len(local)
    pixels=rgb.reshape(-1,3)[np.concatenate(indices)]
    pixels=pixels[(pixels.min(axis=1)>3/255)&(pixels.max(axis=1)<250/255)]
    return srgb_to_oklab(pixels)


def fit_skin_residual(source,anchor,source_mask,anchor_mask,*,target_policy='observe',max_delta=.008):
    target_policy=_target_policy(target_policy)
    max_delta=_bounded_real(max_delta,.012,'Skin residual bound must be within [0,.012] OKLab')
    report={'schema':'echo-skin-residual-v1','target_policy':target_policy,
        'target_status':'confirmed_by_caller' if target_policy=='confirmed_same_subject' else 'unconfirmed_candidate',
        'same_subject_verified':False,'accepted':False,'status':'not_measurable',
        'max_delta':float(max_delta),'delta_ab':[0.,0.],
        'lightness_policy':'retain_base_oklab_lightness','fitting_partition':'checkerboard_16px_even',
        'physical_skin_color_verified':False}
    s=_samples(source,split_sampling_mask(source_mask));r=_samples(anchor,split_sampling_mask(anchor_mask))
    report.update(source_fit_samples=len(s),anchor_fit_samples=len(r))
    if min(len(s),len(r))<64:
        report['reason']='insufficient_unclipped_face_samples';return report
    delta=np.median(r[:,1:],axis=0)-np.median(s[:,1:],axis=0)
    requested=delta.copy();norm=float(np.linalg.norm(delta))
    if norm<1e-7:delta[:]=0
    elif norm>max_delta:delta*=max_delta/norm
    if target_policy=='observe':delta[:]=0
    report.update(status='candidate',delta_ab=delta.tolist(),requested_delta_ab=requested.tolist(),bounded=norm>max_delta)
    return report


def apply_skin_residual(base,skin_mask,plan,*,protected_mask=None,strength=.65,tile_rows=128):
    rgb=checked_rgb(base);mask=checked_mask(skin_mask,rgb.shape[:2])
    protection=np.zeros_like(mask) if protected_mask is None else checked_mask(protected_mask,mask.shape)
    if not isinstance(plan,dict) or plan.get('schema')!='echo-skin-residual-v1':raise ValueError('Invalid skin plan')
    policy=_target_policy(plan.get('target_policy'))
    target_status='confirmed_by_caller' if policy=='confirmed_same_subject' else 'unconfirmed_candidate'
    if any(plan.get(key)is not False for key in ('accepted','same_subject_verified','physical_skin_color_verified')):
        raise ValueError('A skin residual plan cannot assert approval or verified skin truth')
    if plan.get('target_status')!=target_status or plan.get('lightness_policy')!='retain_base_oklab_lightness':
        raise ValueError('Inconsistent skin target or lightness policy')
    status=plan.get('status')
    if not isinstance(status,str) or status not in {'candidate','not_measurable'}:
        raise ValueError('Invalid skin plan status')
    for key in ('source_fit_samples','anchor_fit_samples'):
        count=plan.get(key)
        if type(count)is not int or not 0<=count<=20000 or (status=='candidate' and count<64):
            raise ValueError('Invalid skin fitting sample count')
    try:delta=np.asarray(plan.get('delta_ab'),dtype=np.float32)
    except (TypeError,ValueError) as exc:raise ValueError('Invalid skin residual') from exc
    cap=_bounded_real(plan.get('max_delta'),.012,'Invalid skin cap')
    if delta.shape!=(2,) or not np.all(np.isfinite(delta)) or np.linalg.norm(delta)>cap+1e-7:raise ValueError('Unbounded skin residual')
    if (status=='not_measurable' or policy=='observe') and np.any(delta):
        raise ValueError('A measurement-only plan cannot carry an active skin residual')
    strength=_bounded_real(strength,1,'Invalid skin strength')
    if type(tile_rows)is not int or not 1<=tile_rows<=1024:raise ValueError('Invalid tile_rows')
    result=rgb.copy();report={'accepted':False,'applied':False,'target_policy':policy,'strength':strength,
        'target_status':target_status,'same_subject_verified':False,
        'physical_skin_color_verified':False,'quality_status':'review'}
    if plan.get('status')!='candidate' or plan['target_policy']=='observe' or not np.any(delta) or strength==0:
        report['reason']='measurement_only_or_no_residual';return result,report
    for start in range(0,rgb.shape[0],tile_rows):
        end=min(start+tile_rows,rgb.shape[0]);tile=rgb[start:end]
        weights=mask[start:end]*(1-protection[start:end])*strength
        active=weights>0
        if not active.any():continue
        lab=srgb_to_oklab(tile);lab[...,1:]+=weights[...,None]*delta
        changed=oklab_to_srgb(lab)
        if np.any(active&np.any((changed<0)|(changed>1),axis=-1)):
            return rgb.copy(),{**report,'reason':'gamut_risk_withdrew_entire_residual'}
        result[start:end]=np.where(active[...,None],changed,tile)
    report.update(applied=bool(np.any(result!=rgb)),reason='bounded_uniform_chroma_candidate',
        protected_changed_pixels=int(np.count_nonzero(np.any(result[protection==1]!=rgb[protection==1],axis=-1))))
    return result,report

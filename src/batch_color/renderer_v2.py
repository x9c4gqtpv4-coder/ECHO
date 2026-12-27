"""Opt-in floating two-region renderer; the frozen A0 is never modified.

Uses the existing bounded OKLab colour formula with floating masks and pixels.
Perception can be fine-grained while rendering remains background + whole person.
No resize, generative operation, intermediate encoding or quality approval.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .color import srgb_to_oklab, oklab_to_srgb
from .fast_render import try_render_float
from .sku_pipeline import RegionStats
from .transfer import _bounded_luminance_curve


@dataclass(frozen=True)
class FloatRegionPlan:
    name: str
    mask: np.ndarray
    source: RegionStats
    target: RegionStats
    strength: float
    luminance_cap: float
    chroma_cap: float


def checked_rgb(rgb):
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 2:
        raise ValueError('Expected HxWx3 floating sRGB')
    if not np.issubdtype(a.dtype,np.floating) or not np.all(np.isfinite(a)):
        raise ValueError('RGB must be finite floating values')
    if np.min(a)<0 or np.max(a)>1:
        raise ValueError('RGB must be in [0,1]')
    if a.shape[0]*a.shape[1]>32_000_000:
        raise ValueError('Floating renderer exceeds 32 megapixel admission limit')
    return a.astype(np.float32,copy=False)


def checked_mask(mask,shape):
    a=np.asarray(mask,dtype=np.float32)
    if a.shape!=shape or not np.all(np.isfinite(a)) or np.min(a)<0 or np.max(a)>1:
        raise ValueError('Mask must be finite, exact-size and in [0,1]')
    return a


def float_region_stats(rgb,mask,*,min_pixels=128,max_samples=30000):
    rgb=checked_rgb(rgb);mask=checked_mask(mask,rgb.shape[:2])
    if (type(min_pixels)is not int or min_pixels<1 or type(max_samples)is not int
            or not min_pixels<=max_samples<=200000):
        raise ValueError('Invalid sample limits')
    selected=mask.ravel()>=.95
    count=int(np.count_nonzero(selected))
    if count<min_pixels:raise ValueError('Insufficient confident region pixels')
    ranks=np.linspace(0,count-1,min(count,max_samples),dtype=np.int64)
    chunks=[];seen=0
    # Bound index memory independently of full-resolution region area.
    for start in range(0,selected.size,131072):
        local=np.flatnonzero(selected[start:start+131072])
        lo,hi=np.searchsorted(ranks,[seen,seen+len(local)])
        if hi>lo:chunks.append(local[ranks[lo:hi]-seen]+start)
        seen+=len(local)
    indices=np.concatenate(chunks)
    pixels=rgb.reshape(-1,3)[indices]
    lab=srgb_to_oklab(pixels)
    return RegionStats(count,tuple(float(v) for v in np.quantile(lab[:,0],[.05,.1,.25,.5,.75,.9,.95])),
                       float(np.median(lab[:,1])),float(np.median(lab[:,2])),
                       float(100*np.mean(np.any((pixels<=1/255)|(pixels>=254/255),axis=1))))


def _validate_stats(s,*,target=False):
    if not isinstance(s,RegionStats):raise ValueError('Expected RegionStats')
    q=np.asarray(s.l_quantiles,dtype=float)
    if q.shape!=(7,) or not np.all(np.isfinite(q)):
        raise ValueError('Region statistics require seven finite luminance values')
    # Observed quantiles are ordered in [0,1]. The frozen A0 scene target adds
    # at most +/-0.10 * 0.60 per quantile; those requested targets can cross an
    # endpoint or each other. The unchanged legacy curve bounds/monotonizes
    # them, so do not reject valid legacy requests before that step.
    lower,upper=(-.06,1.06) if target else (0.,1.)
    if not target and np.any(np.diff(q)<0):
        raise ValueError('Observed region quantiles must be ordered')
    if np.min(q)<lower or np.max(q)>upper or not np.all(np.isfinite([s.a_median,s.b_median])):
        raise ValueError('Invalid region statistics')


def render_base(source,plans,*,protected_mask=None,tile_rows=128):
    rgb=checked_rgb(source)
    if type(tile_rows)is not int or not 1<=tile_rows<=1024:raise ValueError('Invalid tile_rows')
    protection=None if protected_mask is None else checked_mask(protected_mask,rgb.shape[:2])
    if len(plans)>2:raise ValueError('Base rendering supports at most two complementary regions')
    curves=[];names=set()
    for p in plans:
        if not isinstance(p,FloatRegionPlan) or not p.name or p.name in names:raise ValueError('Unique named region plans required')
        names.add(p.name);m=checked_mask(p.mask,rgb.shape[:2])
        if curves and np.max(curves[0][1]+m)>1.00001:
            raise ValueError('Base region masks overlap beyond unity')
        for value,cap in ((p.strength,1),(p.luminance_cap,.12),(p.chroma_cap,.08)):
            if not np.isscalar(value) or not np.isfinite(value) or not 0<=value<=cap:raise ValueError('Invalid bounded region parameter')
        _validate_stats(p.source);_validate_stats(p.target,target=True)
        x,y=_bounded_luminance_curve(p.source.l_quantiles,p.target.l_quantiles)
        da=float(np.clip(p.target.a_median-p.source.a_median,-p.chroma_cap,p.chroma_cap))
        db=float(np.clip(p.target.b_median-p.source.b_median,-p.chroma_cap,p.chroma_cap))
        identity=p.source.l_quantiles==p.target.l_quantiles and p.source.a_median==p.target.a_median and p.source.b_median==p.target.b_median
        curves.append((p,m,x,y,da,db,identity))
    def report(output,clipped=0,editable_count=0):
        return {'schema':'echo-floating-two-region-v1','accepted':False,
            'no_op':bool(np.array_equal(rgb,output)),'intermediate_quantization':False,
            'color_formula':'legacy_bounded_oklab_two_region','frozen_a0_modified':False,
            'editable_pixels':editable_count,'gamut_clipped_pixels':clipped,
            'gamut_clipped_fraction':clipped/max(editable_count,1),
            'protected_changed_pixels':0 if protection is None else int(np.count_nonzero(np.any(output[protection==1]!=rgb[protection==1],axis=-1))),
            'plans':[{'name':p.name,'strength':p.strength,'luminance_cap':p.luminance_cap,'chroma_cap':p.chroma_cap} for p in plans]}
    if not any(not identity and p.strength>0 for p,m,x,y,da,db,identity in curves):
        output=rgb.copy()
        return output,report(output)
    native=try_render_float(rgb,curves,protection,tile_rows)
    if native is not None:
        output,clipped,editable_count=native
        return output,report(output,clipped,editable_count)
    output=rgb.copy();clipped=0;editable_count=0
    for start in range(0,rgb.shape[0],tile_rows):
        end=min(start+tile_rows,rgb.shape[0]);tile=rgb[start:end]
        lab=srgb_to_oklab(tile);delta=np.zeros_like(lab);weight=np.zeros(tile.shape[:2],np.float32)
        for p,m,x,y,da,db,identity in curves:
            if identity or p.strength==0:continue
            w=m[start:end]*p.strength
            if protection is not None:w*=1-protection[start:end]
            delta[...,0]+=w*np.clip(np.interp(lab[...,0],x,y)-lab[...,0],-p.luminance_cap,p.luminance_cap)
            delta[...,1]+=w*da;delta[...,2]+=w*db;weight+=w
        if not np.any(weight):continue
        candidate=oklab_to_srgb(lab+delta)
        edit=weight>0
        clipped+=int(np.count_nonzero(edit&np.any((candidate<0)|(candidate>1),axis=-1)))
        editable_count+=int(edit.sum())
        output[start:end]=np.where(edit[...,None],np.clip(candidate,0,1),tile)
    return output,report(output,clipped,editable_count)

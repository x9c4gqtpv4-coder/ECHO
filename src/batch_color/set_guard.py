"""Preview-only vetoes for automatic shared targets. No masks or target colours are inferred here."""
from dataclasses import dataclass

import numpy as np

from .baseline import A0_BASELINE as POLICY
from .color import srgb_to_oklab
from .transfer import _bounded_luminance_curve


@dataclass(frozen=True)
class Probe:
    fabric: np.ndarray | None
    skin: np.ndarray | None


def probe_subject(preview, matte):
    """Robust samples of an interior colour and warm tones. Never use these as edit regions."""
    rgb = np.asarray(preview)
    core = np.asarray(matte) >= 245
    y, x = np.nonzero(core)
    if len(y) < 256:
        return Probe(None, None)
    # Restrict to a central band of the subject, not the image, and skip mixed prints.
    x0, x1 = np.quantile(x, (.02, .98))
    y0, y1 = y[0], y[-1]
    center = ((np.abs(x-(x0+x1)/2) < .20*(x1-x0))
              & (y>y0+.35*(y1-y0)) & (y<y0+.57*(y1-y0)))
    r, g, b = rgb[y, x].astype(np.int16).T
    warm = (r>g+16) & (g>b+3) & (r>b+48) & (g>35) & (r<251)
    skin = fabric = None
    if warm.sum() >= max(64, len(x)//100):
        skin = srgb_to_oklab(np.median(rgb[y[warm], x[warm]],axis=0).astype(np.float32)/255)
    if center.sum() >= 128 and warm[center].mean() < .25:
        pixels = srgb_to_oklab(rgb[y[center], x[center]].astype(np.float32)/255)
        median = np.median(pixels, axis=0)
        close = np.linalg.norm(pixels-median, axis=1) < .086
        if close.mean() >= .64:
            fabric = np.median(pixels[close], axis=0)
    return Probe(fabric, skin)


def _delta(src, target, sample):
    x,y = _bounded_luminance_curve(src.l_quantiles, target.l_quantiles)
    raw = [np.interp(sample[0], x, y)-sample[0],
           target.a_median-src.a_median, target.b_median-src.b_median]
    caps = np.array([POLICY.person_luminance_cap, POLICY.person_chroma_cap, POLICY.person_chroma_cap])
    return np.clip(raw, -caps, caps)


def _spread(values):
    return float(np.linalg.norm(values[:,None]-values[None,:], axis=2).max()*100)


def exposure_cap(source, target, requested):
    """Avoid moving past the reference median or pushing intact tails into clipping."""
    cap = POLICY.background_luminance_cap
    if not requested:
        return 0.
    x, y = _bounded_luminance_curve(source.l_quantiles, target.l_quantiles)
    q = np.asarray(source.l_quantiles)
    lo, mid, hi = np.clip(np.interp(q,x,y)-q, -cap, cap)[[0,3,6]]
    goal = target.l_quantiles[3] - q[3]
    if abs(mid) > .001:
        cap = min(cap, abs(goal)/requested) if goal*mid>0 else 0.
    if hi > 0 and q[6] < .99:
        cap = min(cap, (.997-q[6])/requested)
    if lo < 0 and q[0] > .01:
        cap = min(cap, (q[0]-.003)/requested)
    return float(cap)


def plan_strengths(people, samples, target, strength):
    """Choose only a smaller scalar on the original A0 curve. All subject pixels stay coupled."""
    if len(people)!=len(samples) or not people or not 0 <= strength <= 1:
        raise ValueError("Invalid shared target samples")
    limits = []
    for src, sample in zip(people, samples, strict=True):
        # A warm swatch can veto a chromatic shift, never a normal A0 exposure change.
        cap = strength
        if sample.skin is not None:
            change = _delta(src, target, sample.skin)
            cap = min(strength, .009/max(1e-8, np.linalg.norm(change[1:])))
        limits.append(float(cap))
    audit = dict(comparable_proxy=False, physical_color_verified=False, requested=strength,
                 skin_limited=[v < strength for v in limits], metric="100x_oklab_preview")
    if len(samples)<2 or any(p.fabric is None for p in samples):
        return limits, audit
    base = np.stack([p.fabric for p in samples])
    before = _spread(base)
    if before > 14 or _spread(base[:,1:]) > 6:
        return limits, audit
    delta = np.stack([_delta(s, target, p) for s,p in zip(people,base,strict=True)])
    original = _spread(base + delta*strength)
    chosen = np.array(limits)
    predicted = _spread(base+delta*chosen[:,None])
    # Only attenuate when evidence shows a material regression. No local recolouring.
    if predicted > before + .15:
        # Project the group's predicted centre onto each permitted segment.
        # Never reverse the A0 adjustment or turn up an individual frame.
        centre = np.mean(base+delta*chosen[:,None],axis=0)
        norm2 = np.sum(delta**2,axis=1)
        optimum = np.divide(np.sum((centre-base)*delta,axis=1),norm2,
                            out=chosen.copy(),where=norm2>1e-8)
        trial = np.clip(optimum, 0, chosen)
        score = _spread(base+delta*trial[:,None])
        if score < predicted:
            chosen, predicted = trial, score
        if predicted > before+.15:
            chosen, predicted = np.zeros_like(chosen), before
    audit.update(comparable_proxy=True, before_spread=round(before,4),
                 base_spread=round(original,4), chosen_spread=round(predicted,4))
    return chosen.tolist(), audit

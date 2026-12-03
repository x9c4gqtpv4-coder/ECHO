"""Display-referred CIELAB D65 / CIEDE2000 measurements, independent of A0.

Formula: CIEDE2000, Sharma/Wu/Dalal (2005). Implemented from the mathematical
definition; validated against all 34 published supplementary pairs. Region
summaries compare robust luminance-rank bins, NOT spatially corresponding
pixels or physical skin reflectance. A caller must establish comparability.
"""
from __future__ import annotations

import numpy as np


def _triplets(values, name):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{name} must be numeric colour triplets') from error
    if array.ndim < 1 or array.shape[-1] != 3 or not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite, nonempty (...,3) colour triplets')
    return array


def _circular_median_degrees(values):
    """Observed-angle circular median; avoids +179/-179 averaging to zero."""
    distance = np.abs((values[:, None]-values[None, :]+180)%360-180)
    return float(values[np.argmin(np.sum(distance, axis=1))])


def srgb_to_cielab(rgb):
    """Convert encoded sRGB [0,1] to float64 CIELAB, D65/2-degree white."""
    rgb = _triplets(rgb, 'sRGB')
    if np.any(rgb < 0) or np.any(rgb > 1):
        raise ValueError('sRGB samples must lie in [0,1]')
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    matrix = np.array([[.4124564, .3575761, .1804375],
                       [.2126729, .7151522, .0721750],
                       [.0193339, .1191920, .9503041]])
    xyz = (linear @ matrix.T) / np.array([.95047, 1., 1.08883])
    delta = 6/29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz/(3*delta**2) + 4/29)
    return np.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]),
                     200*(f[..., 1]-f[..., 2])), axis=-1)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 (kL=kC=kH=1), broadcasting finite CIELAB triplets."""
    left, right = np.broadcast_arrays(_triplets(lab1, 'Lab1'), _triplets(lab2, 'Lab2'))
    if np.max(np.abs(left)) > 10000 or np.max(np.abs(right)) > 10000:
        raise ValueError('CIELAB magnitudes outside the supported numerical range')
    l1, a1, b1 = np.moveaxis(left, -1, 0)
    l2, a2, b2 = np.moveaxis(right, -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    mean_c = (c1+c2)/2
    g = .5*(1-np.sqrt(mean_c**7/(mean_c**7+25.**7)))
    ap1, ap2 = a1*(1+g), a2*(1+g)
    cp1, cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    hp1 = np.mod(np.degrees(np.arctan2(b1, ap1)), 360.)
    hp2 = np.mod(np.degrees(np.arctan2(b2, ap2)), 360.)
    hp1, hp2 = np.where(cp1 == 0, 0., hp1), np.where(cp2 == 0, 0., hp2)
    dl, dc = l2-l1, cp2-cp1
    dh = hp2-hp1
    product_zero = (cp1*cp2 == 0)
    dh = np.where(product_zero, 0., np.where(dh > 180, dh-360, np.where(dh < -180, dh+360, dh)))
    dh_term = 2*np.sqrt(cp1*cp2)*np.sin(np.radians(dh/2))
    mean_l, mean_cp = (l1+l2)/2, (cp1+cp2)/2
    mean_h = np.where(product_zero, hp1+hp2,
                      np.where(np.abs(hp1-hp2) <= 180, (hp1+hp2)/2,
                               np.where(hp1+hp2 < 360, (hp1+hp2+360)/2, (hp1+hp2-360)/2)))
    t = (1-.17*np.cos(np.radians(mean_h-30))+.24*np.cos(np.radians(2*mean_h))
         +.32*np.cos(np.radians(3*mean_h+6))-.20*np.cos(np.radians(4*mean_h-63)))
    sl = 1+.015*(mean_l-50)**2/np.sqrt(20+(mean_l-50)**2)
    sc, sh = 1+.045*mean_cp, 1+.015*mean_cp*t
    rotation = 30*np.exp(-((mean_h-275)/25)**2)
    rt = -2*np.sqrt(mean_cp**7/(mean_cp**7+25.**7))*np.sin(np.radians(2*rotation))
    dl, dc, dh_term = dl/sl, dc/sc, dh_term/sh
    return np.sqrt(np.maximum(0., dl*dl+dc*dc+dh_term*dh_term+rt*dc*dh_term))


def _region_samples(image, mask, max_samples):
    # Keep the full image in its existing precision; convert only sampled RGB
    # triplets to float64 for colourimetry (a full 32 MP copy costs 768 MB).
    rgb = np.asarray(image)
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size
            or rgb.shape[0]*rgb.shape[1] > 32_000_000
            or not np.issubdtype(rgb.dtype, np.number) or not np.all(np.isfinite(rgb))
            or np.any(rgb < 0) or np.any(rgb > 1)):
        raise ValueError('Region image must be HxWx3 encoded sRGB in [0,1]')
    support = np.asarray(mask)
    if support.shape != rgb.shape[:2] or not np.all(np.isfinite(support)):
        raise ValueError('Region mask must be finite and match image dimensions exactly')
    if np.any(support < 0) or np.any(support > 1):
        raise ValueError('Region mask must be normalized to [0,1]')
    chosen = support >= .95
    total = int(np.count_nonzero(chosen))
    # Sample deterministic ranks without allocating the full selected RGB array.
    if not total:
        return np.empty((0, 3)), {'core_pixels': 0, 'sampled_pixels': 0,
                                 'usable_pixels': 0, 'discarded_fraction': None}
    ranks = np.linspace(0, total-1, min(total, max_samples)).astype(np.int64)
    chunks, count = [], 0
    selected, flat = chosen.ravel(), rgb.reshape(-1, 3)
    for start in range(0, selected.size, 131072):
        local = np.flatnonzero(selected[start:start+131072])
        lo, hi = np.searchsorted(ranks, [count, count+len(local)])
        if hi > lo:
            chunks.append(flat[start+local[ranks[lo:hi]-count]])
        count += len(local)
    pixels = np.concatenate(chunks)
    valid = np.all((pixels > 1/65535) & (pixels < 1-1/65535), axis=1)
    return srgb_to_cielab(pixels[valid]) if np.any(valid) else np.empty((0, 3)), {
        'core_pixels': total, 'sampled_pixels': len(pixels),
        'usable_pixels': int(valid.sum()), 'discarded_fraction': float(1-valid.mean()),
    }


def measure_region_pair(source, reference, source_mask, reference_mask, *,
                        min_pixels=64, max_samples=20000, quantiles=5):
    """Compare paired-region luminance-rank-bin Lab medians.

    All signed differences are reference minus source. The reported median/P90
    aggregate BIN distances, not per-pixel ΔE and not aligned anatomy. Distinct
    poses/lighting can remain incomparable even when status is 'measured'. No
    acceptance threshold or physical colour accuracy is inferred here.
    """
    if type(min_pixels) is not int or min_pixels < 4:
        raise ValueError('min_pixels must be an integer >=4')
    if type(max_samples) is not int or not min_pixels <= max_samples <= 200000:
        raise ValueError('max_samples must be an integer in [min_pixels,200000]')
    if type(quantiles) is not int or not 1 <= quantiles <= 20:
        raise ValueError('quantiles must be an integer in [1,20]')
    s, source_info = _region_samples(source, source_mask, max_samples)
    r, reference_info = _region_samples(reference, reference_mask, max_samples)
    report = {
        'metric': 'CIEDE2000', 'measurement_version': 1,
        'color_space': 'CIELAB', 'white_point': 'D65', 'observer': '2_degree',
        'parameters': {'kL': 1., 'kC': 1., 'kH': 1.},
        'method': 'equal_luminance_rank_bins_median_lab',
        'scope': 'display_referred_bin_distance_not_pixel_correspondence_or_reflectance',
        'signed_difference': 'reference_minus_source',
        'comparability_verified': False, 'physical_skin_color_verified': False,
        'status': 'not_measurable', 'delta_e00_median': None, 'delta_e00_p90': None,
        'delta_l_median': None, 'delta_chroma_median': None,
        'hue_difference_degrees_median': None, 'bins': [],
        'source': source_info, 'reference': reference_info,
    }
    if len(s) < min_pixels or len(r) < min_pixels:
        report['reason'] = 'insufficient_unclipped_core_samples'
        return report
    bins = min(quantiles, len(s)//4, len(r)//4)
    s = np.stack([np.median(x, axis=0) for x in np.array_split(s[np.argsort(s[:, 0], kind='stable')], bins)])
    r = np.stack([np.median(x, axis=0) for x in np.array_split(r[np.argsort(r[:, 0], kind='stable')], bins)])
    de = delta_e_2000(s, r)
    sc, rc = np.linalg.norm(s[:, 1:], axis=1), np.linalg.norm(r[:, 1:], axis=1)
    hue = (np.degrees(np.arctan2(r[:, 2], r[:, 1])-np.arctan2(s[:, 2], s[:, 1]))+180)%360-180
    hue_valid = (sc > 1e-4) & (rc > 1e-4)
    report.update(status='measured', delta_e00_median=float(np.median(de)),
                  delta_e00_p90=float(np.quantile(de, .9)),
                  delta_l_median=float(np.median(r[:, 0]-s[:, 0])),
                  delta_chroma_median=float(np.median(rc-sc)),
                  hue_difference_degrees_median=_circular_median_degrees(hue[hue_valid]) if np.any(hue_valid) else None)
    report['bins'] = [
        {'rank_fraction': [(i/bins), ((i+1)/bins)], 'source_lab': sl.tolist(),
         'reference_lab': rl.tolist(), 'delta_e00': float(d),
         'delta_l': float(rl[0]-sl[0]), 'delta_a': float(rl[1]-sl[1]),
         'delta_b': float(rl[2]-sl[2])}
        for i, (sl, rl, d) in enumerate(zip(s, r, de))]
    return report

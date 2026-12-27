"""Fast colour-line refinement of a *foreground* segmentation proposal.

Estimate the two local colours on a small grid. Only evaluate pixels close to
both classes, using the original RGB at every such pixel. No resampled output
alpha, and no global foreground colour assumption for multicoloured outfits.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageFilter


def _sum_window(values, radius):
    """Summed-area windows clipped to the image; never mirror missing evidence."""
    h, w = values.shape[:2]
    area = np.zeros((h + 1, w + 1, values.shape[2]), np.float64)
    np.cumsum(values, axis=1, dtype=np.float64, out=area[1:, 1:])
    np.cumsum(area, axis=0, out=area)
    y, x = np.arange(h), np.arange(w)
    y0, y1 = np.maximum(y-radius, 0), np.minimum(y+radius+1, h)
    x0, x1 = np.maximum(x-radius, 0), np.minimum(x+radius+1, w)
    vertical = area[y1] - area[y0]
    return (vertical.take(x1, axis=1) - vertical.take(x0, axis=1)).astype(np.float32)


def _samples(rgb, texture, seeds, radius):
    data = np.empty((*rgb.shape[:2], 5), np.float32)
    data[:, :, :3] = rgb
    data[:, :, 3] = np.einsum("ijk,ijk->ij", rgb, rgb) + texture
    data[:, :, 4] = 1
    data[~seeds] = 0
    total = _sum_window(data, radius)
    total[..., :4] /= np.maximum(total[..., 4:], 1)
    mean = total[..., :3]
    variance = np.maximum(0, total[..., 3] - np.einsum("ijk,ijk->ij", mean, mean))
    return mean, variance, total[..., 4]


def _ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _pattern_variance(peak, outside, radius):
    # Periodic backdrops have a wide but bounded colour range. Estimate the
    # envelope of observed squared deviations rather than assuming Gaussian
    # tails. Sparse, irregular peaks keep a high rejection threshold.
    peak[~outside] = 0
    moments = _sum_window(np.dstack((peak, peak*peak, outside)), radius+1)
    count = np.maximum(moments[..., 2], 1)
    mean = moments[..., 0] / count
    spread = np.sqrt(np.maximum(0, moments[..., 1]/count - mean*mean))
    # Projection rejects excursions within four times the supplied variance.
    return .27 * (mean + 1.3*spread)


def _fields(rgb, prior, radius, original, step, diagnostics=None):
    # A one-cell guard excludes mixed pixels and small contour offsets from
    # the training samples. Exterior/foreground must both have local support.
    # Grid means alone can erase a repeating weave or patterned backdrop.
    # Stagger a second sample across cells so a repeating knit or backdrop
    # cannot always land between two grid points. Never rescan the full image.
    detail = original[::step, ::step] - rgb
    texture = np.einsum("ijk,ijk->ij", detail, detail)
    if step > 1:
        y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        iy = np.minimum(y*step + x % step, original.shape[0]-1)
        ix = np.minimum(x*step + y % step, original.shape[1]-1)
        detail = original[iy, ix] - rgb
        np.maximum(texture, np.einsum("ijk,ijk->ij", detail, detail), out=texture)
    lo = np.asarray(prior.filter(ImageFilter.MinFilter(3)))
    hi = np.asarray(prior.filter(ImageFilter.MaxFilter(3)))
    fg, vf, nf = _samples(rgb, texture, lo >= 233, radius)
    bg, vb, nb = _samples(rgb, texture, hi <= 22, radius)
    # A missed shoulder or strand can be in the nominal background. Reuse a
    # single robust background estimate for both hard edges and soft hair.
    # Replace the ordinary estimate only with substantial, quieter support.
    p = np.asarray(prior, np.float32) / 255
    delta = rgb - bg
    error = texture + np.einsum("ijk,ijk->ij", delta, delta)
    clean = (p < .065) & (texture < 150) & (error < 64 + .5*vb)
    backdrop, noise, support = _samples(rgb, texture, clean, 2*radius)
    stable = (support > np.maximum(2*nb, 8)) & (nb > 3) & (noise < np.minimum(90, .30*vb))
    bg[stable] = backdrop[stable]
    vb[stable] = noise[stable]
    axis = fg - bg
    separation = np.einsum("ijk,ijk->ij", axis, axis)
    busy = (nf > 3) & (nb > 6) & (vb > 400) & (separation > 3*vb) & (vf < .01*separation)
    if np.any(busy):
        d = original[::step, ::step] - bg
        peak = np.einsum("ijk,ijk->ij", d, d)
        if step > 1:
            d = original[iy, ix] - bg
            np.maximum(peak, np.einsum("ijk,ijk->ij", d, d), out=peak)
        estimate = _pattern_variance(peak, hi == 0, radius)
        trusted = busy & (estimate > .16*vb)
        vb[trusted] = np.minimum(vb[trusted], estimate[trusted])
    confidence = _ramp(np.minimum(nf, nb) / (2 * radius + 1))
    # A small difference can be decisive when BOTH sides are locally quiet.
    # Noise rapidly restores the conservative floor on textured materials.
    uncertainty = vf + vb
    quiet = 1 - _ramp(uncertainty/24)
    confidence *= _ramp((separation - 64 + 32*quiet) / (180 - 108*quiet + 5*uncertainty))
    # Interpolate weighted moments, not missing samples padded with black.
    fields = np.dstack((bg, axis, vf, vb, np.ones_like(vb))) * confidence[..., None]
    # Very narrow, disconnected-looking strands may have only intermediate
    # prior values. Solve local colour versus coverage for those soft samples,
    # but only beside a stable, independently sampled background.
    soft = (p > .025) & (p < .94) & ((nf < 2) | (nb < 2))
    if np.any(soft):
        # Intersecting fibres can cover the first background ring completely.
        # Borrow only a flat, well-supported outer colour, never an alpha or
        # foreground estimate. Conflicting backdrops leave the prior alone.
        starved = soft & (confidence < .2) & (support < 18)
        if np.any(starved):
            far, spread, count = _samples(rgb, texture, clean, 4*radius+1)
            use = starved & (count > 40) & (spread < 80)
            backdrop[use], noise[use], support[use] = far[use], spread[use], count[use]
        useful = soft & (support > 8) & (noise < 140)
        samples = np.dstack(((rgb-backdrop)*p[..., None], p*p, useful))
        samples[~useful] = 0
        fit = _sum_window(samples, 2)
        line = fit[..., :3] / np.maximum(fit[..., 3:4], .035)
        # A weak prior can extrapolate past black or white and erase a real
        # strand. Shorten the entire colour vector, preserving its direction.
        limit = np.where(line < 0, backdrop, 255-backdrop)
        extent = np.max(np.abs(line) / np.maximum(limit, 1.e-6), axis=2)
        line /= np.maximum(extent[..., None], 1)
        strength = np.einsum("ijk,ijk->ij", line, line)
        w = .98 * _ramp((fit[..., 4] - 2)/5) * _ramp((strength-324)/1200)
        w *= _ramp((140-noise)/96) * _ramp((support-6)/18) * _ramp((.96-p)/.25)
        w *= 1 - confidence
        fields += np.dstack((backdrop, line, np.full_like(noise, 150), noise, np.ones_like(p))) * w[..., None]
    if diagnostics is not None:
        boundary = (lo < 160) & (hi > 95)
        both = boundary & (nf >= 2) & (nb >= 2)
        weak = int(np.count_nonzero(boundary & (fields[..., -1] < .2)))
        close = int(np.count_nonzero(both & (separation < 64)))
        n = int(np.count_nonzero(boundary))
        reasons = []
        if close > n*.15:
            reasons.append("edge_low_contrast")
        if not n or weak > n*.40:
            reasons.append("edge_missing_support")
        diagnostics.update(edge_cells=n, weak_edge_cells=weak, low_contrast_cells=close,
                           review_reasons=reasons)
    return fields


def _project(rgb, prior, field, *, unmix=False):
    # Unpack once into contiguous planes. Project RGB - background onto the
    # foreground - background vector, then measure the squared residual.
    bg_r, bg_g, bg_b, dr, dg, db, vf, vb, weight = field.T.copy()
    scale = 1 / np.maximum(weight, 1.e-6)
    dr *= scale
    dg *= scale
    db *= scale
    vf *= scale
    vb *= scale
    r, g, b = rgb.T
    r = r - bg_r*scale
    g = g - bg_g*scale
    b = b - bg_b*scale
    sep = np.maximum(dr*dr + dg*dg + db*db, 1)
    dot = r*dr + g*dg + b*db
    q = np.clip(dot / sep, 0, 1)
    residual = r*r + g*g + b*b - q*(2*dot - q*sep)
    # Reject out-of-line colours (e.g. jewellery or a different garment).
    # Do not turn sensor noise or highlights on opaque cloth into new wisps.
    # A bright background mode can lie beyond the mean, away from F. On
    # a textured backdrop, allow that mode to clear a negative-space slit.
    slack = np.where((dot < 0) & (vb > 300) & (vf < .01*sep), np.minimum(4*vb, .20*sep), 0)
    weight *= 1 - _ramp((residual - 36 - vf*q*q - vb*(1-q)**2 - slack) / (64 + .04*sep))
    floor = 3 + 13*_ramp(vb/24 + sep/2048)
    weight *= np.where(q > prior, _ramp((q*q*sep - floor - 4*vb) / (2*floor + 3*vb)), 1)
    cloth = _ramp((prior-.8)*5) * _ramp((q-.35)/.25)
    weight *= 1 - cloth * (1 - _ramp(((1-q)**2*sep - 16 - 3*vf) / (32 + 3*vf)))
    # Avoid semitransparent pinholes along ribbing immediately inside a
    # confident silhouette. Still allow an actual backdrop-coloured slit.
    weight *= 1 - _ramp((prior-.93)/.06) * _ramp((q-.22)/.32)
    # If foreground and backdrop barely separate, retain the interior
    # estimate. A faint rib can be closer in colour to the backdrop.
    weight *= 1 - _ramp((prior-.78)/.18) * (1 - _ramp((weight-.32)/.36))
    alpha = np.clip(prior + weight * (q - prior), 0, 1)
    if unmix:
        # A straight-alpha PNG otherwise applies the original backdrop twice.
        # Estimate F only at well-supported mixed edges. Limit amplification at
        # low alpha, and never change the RGB of an opaque interior.
        k = weight * (1-alpha)
        k[(alpha < 1/255) | (alpha >= 254/255)] = 0
        # On a clean colour line the needed shift is (1-alpha)*(F-B).
        # Use it directly, avoiding both division near zero and a grey halo
        # when an otherwise reliable correction exceeds the safety limit.
        stable = (1-_ramp(vf/90)) * (1-_ramp((residual-4)/(32+.0008*sep)))
        stable *= 1-_ramp(np.abs(q-alpha)/.10)
        amp = k * (1-_ramp((vb-24)/120)) / np.maximum(alpha, .20)
        for channel, (delta, axis) in enumerate(zip((r, g, b), (dr, dg, db))):
            bounded = np.clip(amp * delta, -80, 80)
            adjusted = rgb[:,channel] + (bounded + stable * (k*axis - bounded))
            rgb[:,channel] = np.rint(np.clip(adjusted, 0, 255))
    return alpha


def refine_person_alpha(image, prior, *, radius=None):
    """Return float32 foreground coverage and diagnostics; never modify inputs.

    RGB and L inputs are 8-bit. A float mask must be in [0, 1]. The radius in
    input pixels sets the local sample window, not a feather/filter width.
    This estimate uses encoded sRGB, not a recovered optical ground truth.
    """
    return _refine(image, prior, radius, as_mask=False)


def refine_person_mask(image, prior, *, radius=None, capture=None):
    """As above, directly return PIL L without a full-frame float roundtrip."""
    return _refine(image, prior, radius, as_mask=True, capture=capture)


def cutout_layers(image, prior):
    """Return a straight foreground estimate and the same matte as calibration."""
    return _refine(image, prior, None, as_mask=True, unmix=True)


def _project_grid(source, out, clean, fields, core, weights, step, guard_step, dx, dy):
    """Portable projection for float coverage or platforms without the native library."""
    h, w = out.shape
    as_mask, unmix = out.dtype == np.uint8, clean is not None
    block = max(1, 65536 // (step*step))
    count = changed = 0
    flat = out.ravel()
    valid = fields[..., -1] > 0
    rows, cols = np.nonzero(valid[:-1, :-1] | valid[1:, :-1] | valid[:-1, 1:] | valid[1:, 1:])
    for pos in range(0, len(rows), block):
        i, j = rows[pos:pos+block], cols[pos:pos+block]
        corners = np.stack((fields[i, j], fields[i, j+1], fields[i+1, j], fields[i+1, j+1]), axis=1)
        data = (weights @ corners).reshape(-1, fields.shape[2])
        y = ((i[:, None] - 1)*step + step//2 + dy).ravel()
        x = ((j[:, None] - 1)*step + step//2 + dx).ravel()
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        if not inside.all():
            y, x, data = y[inside], x[inside], data[inside]
        idx = y*w + x
        old = flat[idx]
        if as_mask:
            old = old.astype(np.float32) / 255
        samples = source.take(idx, axis=0)
        updated = _project(samples, old, data, unmix=unmix)
        protected = (old >= .98) & core[y // guard_step, x // guard_step]
        updated[protected] = old[protected]
        if unmix:
            clean[idx[~protected]] = samples[~protected]
        count += int(np.count_nonzero(data[:, -1] > 0))
        changed += int(np.count_nonzero(np.abs(updated - old) > .5/255))
        flat[idx] = np.rint(updated * 255) if as_mask else updated
    return count, changed


def _refine(image, prior, radius, *, as_mask, unmix=False, capture=None):
    started = time.monotonic()
    if isinstance(image, Image.Image) and image.mode != "RGB":
        raise ValueError("Expected canonical 8-bit RGB")
    if isinstance(prior, Image.Image) and prior.mode != "L":
        raise ValueError("Expected an 8-bit foreground L mask")
    rgb, a = np.asarray(image), np.asarray(prior)
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 3 or rgb.shape[0]*rgb.shape[1] > 32_000_000):
        raise ValueError("Expected 8-bit RGB of 3x3 through 32 megapixels")
    h, w = rgb.shape[:2]
    if a.shape != (h, w):
        raise ValueError("Mask and RGB must have the same geometry")
    if radius is None:
        # Keep both colour classes in reach across a soft proposal and a
        # narrow detached detail, even in small product previews.
        radius = min(64, max(8, min(24, min(h, w)//8), round(max(h, w) / 80)))
    if type(radius) is not int or not 4 <= radius <= 96:
        raise ValueError("radius must be an integer in 4..96")
    if a.dtype == np.uint8:
        out = a.copy() if as_mask else a.astype(np.float32, order="C") / 255
    elif a.dtype.kind == "f" and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1:
        out = a.astype(np.float32, order="C", copy=True)
        a = np.rint(out * 255).astype(np.uint8)
        if as_mask:
            out = a.copy()
    else:
        raise ValueError("Expected uint8 or finite floating point foreground in [0,1]")

    # An opaque knit can contain lines of exactly the backdrop colour. Do not
    # pierce that interior unless an actual mask transition is nearby.
    guard_step = min(5, max(2, radius // 5))
    hard = Image.fromarray(a).reduce(guard_step).filter(ImageFilter.MinFilter(3))
    core = np.asarray(hard) >= 235
    step = max(1, radius // 5, int(np.ceil(np.sqrt(a.size/1_000_000))))
    window = max(1, round(radius / step))
    small = image if isinstance(image, Image.Image) else Image.fromarray(rgb)
    diagnostics = {}
    fields = _fields(np.asarray(small.reduce(step), np.float32),
                     Image.fromarray(a).reduce(step), window, rgb, step, diagnostics)
    # Dense interpolation is only needed between adjacent grid centres with
    # some evidence. All such cells share the same bilinear weights.
    fields = np.pad(fields, ((1, 1), (1, 1), (0, 0)), mode="edge")
    dy, dx = np.divmod(np.arange(step*step, dtype=np.int32), step)
    shift = .5 if step % 2 == 0 else 0.
    fy, fx = (dy + shift) / step, (dx + shift) / step
    weights = np.stack(((1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx), axis=1).astype(np.float32)
    source = np.ascontiguousarray(rgb).reshape(-1, 3)
    clean = source.copy() if unmix else None
    from .fast_render import edge_kernel
    kernel = edge_kernel() if as_mask else None
    if kernel:
        fields = np.require(fields, dtype=np.float32, requirements=['C', 'A'])
        core = np.ascontiguousarray(core, dtype=np.uint8)
        expected = ((h+step-1)//step+2, (w+step-1)//step+2, 9)
        if fields.shape != expected or core.shape != ((h+guard_step-1)//guard_step, (w+guard_step-1)//guard_step):
            raise ValueError("Invalid edge grid")
        counters = np.zeros(2, np.uint64)
        buffers = source, out, clean, core, fields, weights, counters
        kernel(h, w, step, guard_step, *(b.ctypes.data if b is not None else None for b in buffers))
        count, changed = map(int, counters)
    else:
        count, changed = _project_grid(source, out, clean, fields, core, weights, step, guard_step, dx, dy)
    if as_mask and capture is not None:
        capture(source, out, fields, step)
    result = Image.fromarray(out) if as_mask else out
    if unmix:
        result = (Image.fromarray(clean.reshape(h, w, 3)), result)
    return result, {
        **diagnostics, "method": "local_rgb_projection", "radius": radius,
        "projection_backend": "native" if kernel else "numpy",
        "supported_pixels": count, "changed_pixels": changed,
        "physical_alpha_verified": False, "accepted": False,
        "seconds": round(time.monotonic()-started, 5),
    }

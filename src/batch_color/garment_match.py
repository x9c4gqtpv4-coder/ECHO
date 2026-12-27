"""Optional manual-mask garment candidates from original pixels, never product truth.

This route requires an explicit same-style standard and reviewed masks supplied
by the caller. It retains the normal two-region result when evidence or a
held-out display-referred comparison is insufficient. Colour cannot establish
that a mask labels a garment correctly or that a photographed standard is true.
"""
from __future__ import annotations

from numbers import Real

import numpy as np
from PIL import Image, ImageFilter

from .batch_paths import _resolve_input
from .color_metrics import measure_region_pair
from .fast_render import apply_region_plans_fast
from .image_io import load_mask
from .sku_pipeline import RegionPlan, region_stats


def _standard(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError('A garment standard needs RGB and its reviewed support mask')
    rgb, mask = (np.asarray(v) for v in value)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0
            or rgb.shape[0] * rgb.shape[1] > 2_000_000 or min(rgb.shape[:2]) < 3
            or not np.issubdtype(rgb.dtype, np.number) or np.iscomplexobj(rgb) or not np.isfinite(rgb).all()
            or np.any(rgb < 0) or np.any(rgb > 1)):
        raise ValueError('Garment standard must be finite preview RGB in [0,1]')
    if (mask.shape != rgb.shape[:2] or not np.issubdtype(mask.dtype, np.number) or np.iscomplexobj(mask)
            or not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1)):
        raise ValueError('Garment standard support must match RGB and lie in [0,1]')
    return rgb.astype(np.float32), mask.astype(np.float32)


def _part(shape, odd=False):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return ((x // 16 + y // 16) % 2) == int(odd)


def _photo(rgb):
    return Image.fromarray(np.rint(rgb * 255).astype(np.uint8))


def _measure(photo, reference, mask, reference_mask):
    return measure_region_pair(np.asarray(photo, np.float32) / 255,
                               reference, mask.astype(np.float32), reference_mask.astype(np.float32))


def _skin_fraction(pixels):
    """A conservative colour conflict screen, not a skin segmentation model."""
    r, g, b = pixels.T
    return float(np.mean((r > .30) & (r < .96) & (r-g > .035) & (g-b > .015)
                         & (r-g < .27) & (r-b < .40))) if len(pixels) else 0.


def render_garment(image, plans, edge_mix, garment_mask_path, standard, strength):
    """Render base plus a bounded, manually authorised interior garment mapping.

    Every garment endpoint is computed directly from original RGB. The mapped
    endpoint and the base endpoint are combined once through the reviewed mask.
    No background or non-authorised pixel may differ from the normal base.
    """
    if (not isinstance(image, Image.Image) or image.mode != 'RGB'
            or min(image.size) < 3 or image.width * image.height > 32_000_000):
        raise ValueError('Garment rendering requires original RGB through 32 MP')
    if (isinstance(strength, (bool, np.bool_)) or not isinstance(strength, Real)
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError('Garment strength must be finite in [0,1]')
    reference, support = _standard(standard)
    base, report = apply_region_plans_fast(image, plans, edge_mix=edge_mix)
    data = dict(status='withheld', accepted=False, manual_masks_required=True,
                source='original_rgb_single_mapping', physical_product_color_verified=False,
                comparability_verified=False, strength=float(strength), authorised_pixels=0,
                reason='measurement_or_no_strength', fitting='even_16px_checkerboard',
                validation='odd_16px_checkerboard_luminance_rank_bin_de00')
    report['garment_calibration'] = data

    def withheld(reason):
        data.update(reason=reason)
        return base, report

    if not strength:
        return withheld('zero_strength')
    person = next((p for p in plans if p.name == 'person'), None)
    if person is None or person.mask.mode != 'L' or person.mask.size != image.size:
        return withheld('opaque_person_plan_required')
    requested = load_mask(_resolve_input(garment_mask_path), image.size)
    raw = np.asarray(requested)
    interior = np.asarray(person.mask.filter(ImageFilter.MinFilter(5))) == 255
    confident = raw >= 250
    amount = int(confident.sum())
    if amount < 512:
        return withheld('insufficient_reviewed_garment_area')
    outside = int(np.count_nonzero(confident & ~interior))
    data['excluded_boundary_pixels'] = outside
    if outside > max(8, amount * .005):
        return withheld('reviewed_mask_crosses_opaque_person_boundary')
    authority = np.where(interior, raw, 0).astype(np.uint8)
    authority_image = Image.fromarray(authority)
    bbox = authority_image.getbbox()
    if bbox is None:
        return withheld('empty_opaque_garment')
    data['authorised_pixels'] = int(np.count_nonzero(authority))
    step = max(1, (max(image.size) + 511) // 512)
    preview = image.reduce(step)
    base_preview = base.reduce(step)
    selected = np.asarray(authority_image.reduce(step)) >= 250
    target_selected = support >= .99
    fit, held = selected & _part(selected.shape), selected & _part(selected.shape, True)
    target_fit = target_selected & _part(support.shape)
    target_held = target_selected & _part(support.shape, True)
    if min(int(fit.sum()), int(target_fit.sum())) < 128 or min(int(held.sum()), int(target_held.sum())) < 64:
        return withheld('insufficient_independent_fit_and_validation_samples')
    data['original'] = _measure(preview, reference, held, target_held)
    data['base'] = _measure(base_preview, reference, held, target_held)
    if any(data[k]['status'] != 'measured' for k in ['original', 'base']):
        return withheld('unmeasurable_unclipped_validation_samples')
    if data['original']['delta_e00_median'] > 35:
        return withheld('extreme_or_noncomparable_standard_colour')
    source_rgb = np.asarray(preview, np.float32) / 255
    source_skin = _skin_fraction(source_rgb[fit])
    target_skin = _skin_fraction(reference[target_fit])
    data['skin_colour_screen'] = dict(source=source_skin, standard=target_skin,
                                      semantic_skin_verified=False)
    if source_skin > .20 and target_skin < .10 and data['original']['delta_e00_median'] > 8:
        return withheld('skin_colour_conflict_requires_mask_review')
    source_stats = region_stats(preview, Image.fromarray(fit.astype(np.uint8) * 255))
    target_stats = region_stats(_photo(reference), Image.fromarray(target_fit.astype(np.uint8) * 255))
    requested_chroma = np.hypot(target_stats.a_median-source_stats.a_median,
                               target_stats.b_median-source_stats.b_median)
    if requested_chroma > .10 or abs(target_stats.l_quantiles[3]-source_stats.l_quantiles[3]) > .24:
        return withheld('requested_transform_exceeds_comparable_garment_bounds')

    def mapping(photo):
        plan = RegionPlan('garment', Image.new('L', photo.size, 255), source_stats, target_stats,
                          float(strength), .06, .035)
        return apply_region_plans_fast(photo, [plan])

    trial, _ = mapping(preview)
    candidate_preview = Image.composite(trial, base_preview, authority_image.reduce(step))
    data['candidate'] = _measure(candidate_preview, reference, held, target_held)
    if data['candidate']['status'] != 'measured':
        return withheld('candidate_not_measurable')
    before, original, after = (data[k]['delta_e00_median'] for k in ['base', 'original', 'candidate'])
    # Improve the held-out base while avoiding regression from original product
    # colour. This comparison cannot establish physical colour or correspondence.
    if before-after < .15 or after > original+.05:
        return withheld('heldout_colour_did_not_improve_base_without_original_regression')
    old_p90 = min(data[k]['delta_e00_p90'] for k in ['base', 'original'])
    if data['candidate']['delta_e00_p90'] > old_p90+.10:
        return withheld('heldout_worst_bins_regressed')
    mapped, mapping_report = mapping(image.crop(bbox))
    old = np.asarray(image.crop(bbox))
    prior = np.asarray(base.crop(bbox))
    weight = authority_image.crop(bbox)
    mixed = Image.composite(mapped, base.crop(bbox), weight)
    actual = np.asarray(mixed)
    active = np.asarray(weight) > 0
    originally_clear = np.all((old > 1) & (old < 254), axis=2)
    new_clip = active & originally_clear & np.any((actual <= 1) | (actual >= 254), axis=2)
    base_clip = active & originally_clear & np.any((prior <= 1) | (prior >= 254), axis=2)
    extra_clip = int(np.count_nonzero(new_clip & ~base_clip))
    data['additional_clipped_pixels'] = extra_clip
    if extra_clip > max(4, int(active.sum() * .001)):
        return withheld('additional_gamut_clipping_withdrew_entire_garment_mapping')
    output = base.copy()
    output.paste(mixed, bbox)
    # Mapping and downsampling do not commute. Check the actual full-resolution
    # candidate too, not only its inexpensive preliminary preview.
    data['candidate_preview'] = data['candidate']
    data['candidate'] = _measure(output.reduce(step), reference, held, target_held)
    final = data['candidate']
    if (final['status'] != 'measured' or before-final['delta_e00_median'] < .15
            or final['delta_e00_median'] > original+.05 or final['delta_e00_p90'] > old_p90+.10):
        return withheld('final_full_resolution_heldout_regression')
    if image.info.get('icc_profile'):
        output.info['icc_profile'] = image.info['icc_profile']
    data.update(status='applied', reason='bounded_manual_garment_candidate',
                mapping=mapping_report, validation_improvement=round(before-final['delta_e00_median'], 6),
                unauthorised_changed_pixels=0)
    report.update(no_op=False, no_op_reason=None)
    return output, report

"""Reproducible isolated edge validation, never writes to source/approved folders.

Real-image hole proposals are correction hints, not independent ground truth.
No production accuracy or garment color claim is derived from those hints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from batch_color.image_io import load_srgb
from batch_color.mask_edges import EdgeConfig, load_alpha, make_trimap, refine_alpha
from batch_color.mask_edges_cli import save_alpha, edge_preview
from batch_color.safety import atomic_json, file_hash


def metrics(alpha, truth, region):
    error = alpha[region]-truth[region]
    return {"mae": float(np.abs(error).mean()), "mse": float(np.square(error).mean())}


def synthetic(out):
    # Analytic soft silhouette + enclosed background hole + thin translucent line.
    y, x = np.mgrid[:160, :192]
    radius = np.sqrt((x-96)**2+(y-80)**2)
    truth = np.clip((57-radius)/3, 0, 1)
    hole = np.sqrt((x-111)**2+(y-78)**2)
    truth *= np.clip((hole-10)/2, 0, 1)
    strand = .6*np.exp(-((y-(25+.3*x))/1.1)**2)*((x>10)&(x<78))
    truth = np.maximum(truth, strand).astype(np.float32)
    f, b = np.array([.64, .19, .12]), np.array([.18, .48, .73])
    rgb = truth[..., None]*f+(1-truth[..., None])*b
    # Deliberately shifted coarse segmentation, missing both hole and thin line.
    prior = (np.sqrt((x-99)**2+(y-81)**2)<55).astype(np.float32)
    bg = (hole<7).astype(np.float32)
    unknown = (((np.abs(y-(25+.3*x))<4)&(x>8)&(x<80))&~(bg==1)).astype(np.float32)
    t = make_trimap(prior, band=10, sure_background=bg, unknown=unknown)
    # Allow solve around the new hole, not just around a tiny mark.
    t[(hole<17)&(bg==0)] = .5
    alpha, risk, report = refine_alpha(rgb, t, EdgeConfig(tile=128, overlap=24, context=24))
    region = t == .5
    report["truth"] = "analytic_ground_truth; not a production failure-rate estimate"
    report["before"] = metrics(prior, truth, region)
    report["after"] = metrics(alpha, truth, region)
    out.mkdir()
    im = Image.fromarray(np.rint(rgb*255).astype(np.uint8))
    for name, a in (("truth", truth), ("prior", prior), ("trimap", t), ("alpha", alpha), ("risk", risk)):
        save_alpha(out/f"{name}.png", a, bits=16)
    im.save(out/"source.png")
    edge_preview(im, prior, alpha, risk).save(out/"comparison.png")
    atomic_json(out/"report.json", report)
    return report


def real_crop(args, out):
    source, _ = load_srgb(args.source)
    before_hash = file_hash(args.source)
    box = tuple(args.box) if args.box else (0, 0, source.width, source.height)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
        raise ValueError("Crop must be inside original canonical geometry")
    prior = load_alpha(args.prior, source.size)[y0:y1, x0:x1]
    if args.prior_is_background:
        prior = 1-prior
    hint = load_alpha(args.hole_proposal, source.size)[y0:y1, x0:x1]
    crop = source.crop(box)
    t = make_trimap(prior, band=8)
    # Correction proposal with a generous uncertainty band, no traced hard edge.
    support = np.asarray(Image.fromarray((hint>.05).astype(np.uint8)*255).filter(ImageFilter.MaxFilter(25))) > 0
    core = np.asarray(Image.fromarray((hint>.99).astype(np.uint8)*255).filter(ImageFilter.MinFilter(13))) == 255
    if args.foreground_outside_hole:
        # Explicit operator assertion, only for a crop visually inspected as
        # clothing on both sides of the hole. Not inferred from color/threshold.
        t[:] = 1
    t[support], t[core] = .5, 0
    alpha, risk, report = refine_alpha(np.asarray(crop, dtype=np.float32)/255, t)
    out.mkdir()
    crop.save(out/"source.png")
    for name, a in (("prior", prior), ("trimap", t), ("alpha", alpha), ("risk", risk)):
        save_alpha(out/f"{name}.png", a, bits=16)
    edge_preview(crop, prior, alpha, risk).save(out/"mask-comparison.jpg", quality=95)
    # Labeled background-edit stress preview. Uses a constant additive delta;
    # this is NOT the requested reference color grade and not a final product.
    src = np.asarray(crop, dtype=np.float32)/255
    delta = np.array([-.12, .08, .10], np.float32)
    previews = [src, np.clip(src+(1-prior[..., None])*delta, 0, 1),
                np.clip(src+(1-alpha[..., None])*delta, 0, 1)]
    canvas = Image.new("RGB", (crop.width*3, crop.height+30), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, a) in enumerate(zip(("SOURCE", "OLD MASK / TEST SHIFT", "REFINED / TEST SHIFT"), previews)):
        canvas.paste(Image.fromarray(np.rint(a*255).astype(np.uint8)), (i*crop.width, 30))
        draw.text((i*crop.width+4, 8), name, fill="black")
    canvas.save(out/"color-stress-preview.png")
    report.update({"crop_original_pixels": list(box), "source_sha256": before_hash,
                   "source_unchanged": file_hash(args.source) == before_hash,
                   "correction_hint_sha256": file_hash(args.hole_proposal),
                   "independent_reviewed_truth_available": False,
                   "operator_asserted_foreground_outside_hole": args.foreground_outside_hole,
                   "note": "Existing image-specific gap hint used; not independent semantic ground truth. Preview is a stress test, not final grading.",
                   "hint_core_foreground_mean_before": float(prior[core].mean()),
                   "hint_core_foreground_mean_after": float(alpha[core].mean())})
    atomic_json(out/"report.json", report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--source")
    p.add_argument("--prior")
    p.add_argument("--prior-is-background", action="store_true")
    p.add_argument("--foreground-outside-hole", action="store_true", help="Only after visual inspection: the remainder of this crop is foreground")
    p.add_argument("--hole-proposal")
    p.add_argument("--box", nargs=4, type=int)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = {"synthetic": synthetic(out/"synthetic")}
    print("Synthetic:", json.dumps(report["synthetic"]["after"]), flush=True)
    if args.source:
        if not args.prior or not args.hole_proposal:
            p.error("real test needs --prior and --hole-proposal")
        report["real_crop"] = real_crop(args, out/"real-crop")
        print("Real crop:", report["real_crop"]["quality_status"], flush=True)
    atomic_json(out/"validation.json", report)


if __name__ == "__main__":
    main()

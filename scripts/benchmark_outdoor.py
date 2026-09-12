"""Reproducible composition-only counterexample; synthetic, not photo approval."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from batch_color.baseline import A0_BASELINE as B
from batch_color.outdoor import OutdoorAnchor, OutdoorRegion, match_outdoor
from batch_color.safety import atomic_json
from batch_color.image_io import save_srgb
from batch_color.sku_pipeline import (
    RegionPlan, apply_region_plans, background_style_target,
    region_stats, scene_style_target,
)


def scene(horizon):
    pixels = np.zeros((320, 240, 3), dtype=np.uint8)
    pixels[:horizon] = [100, 160, 205]
    pixels[horizon:] = [185, 160, 120]
    person = np.zeros((320, 240), dtype=np.uint8)
    person[90:290, 93:147] = 255
    pixels[person > 0] = [128, 100, 80]
    background = 255-person
    sky, ground = np.zeros_like(person), np.zeros_like(person)
    sky[:horizon] = background[:horizon]
    ground[horizon:] = background[horizon:]
    return Image.fromarray(pixels), [Image.fromarray(x) for x in (background, person, sky, ground)]


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    source, sm = scene(240)
    reference, rm = scene(80)
    sb, sp = region_stats(source, sm[0]), region_stats(source, sm[1])
    rb = region_stats(reference, rm[0])
    target = scene_style_target(sp, sb, rb, luminance_scale=B.person_scene_luminance_scale,
                                chroma_scale=B.person_scene_chroma_scale)
    legacy, _ = apply_region_plans(source, [
        RegionPlan("background", sm[0], sb, background_style_target(sb, rb), B.background_strength,
                   B.background_luminance_cap, B.background_chroma_cap),
        RegionPlan("person", sm[1], sp, target, B.person_strength,
                   B.person_luminance_cap, B.person_chroma_cap)])
    pair = lambda name, s, r: OutdoorAnchor(name, s, r, "user_paired_surface")
    new, report = match_outdoor(source, reference, strength=1., regions=(
        OutdoorRegion("background", sm[0], rm[0], (
            pair("sky", sm[2], rm[2]), pair("ground", sm[3], rm[3]))),
        OutdoorRegion("person", sm[1], rm[1], (pair("same_person", sm[1], rm[1]),))))
    assert np.array_equal(new, source), "Composition-only changes must preserve all source pixels"
    stats = {}
    for name, mask in zip(("person", "sky", "ground"), sm[1:]):
        core = np.asarray(mask) > 0
        stats[name] = {"source_rgb": np.median(np.asarray(source)[core], axis=0).tolist(),
                       "old_a0_rgb": np.median(np.asarray(legacy)[core], axis=0).tolist(),
                       "outdoor_rgb": np.median(np.asarray(new)[core], axis=0).tolist()}
    canvas = Image.new("RGB", (960, 350), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (im, title) in enumerate(zip((source, reference, legacy, new),
            ("SOURCE", "REF: AREA ONLY", "A0: FALSE SHIFT", "OUTDOOR: UNCHANGED"))):
        canvas.paste(im, (i*240, 30))
        draw.text((i*240+5, 8), title, fill="black")
    save_srgb(canvas, directory/"composition-counterexample.png")
    atomic_json(directory/"report.json", {"kind": "synthetic_controlled_counterexample",
        "real_photo_acceptance": False, "old_a0_contract": B.as_dict(), "regions": stats,
        "outdoor": report, "outdoor_exact_identity": True})
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New directory only")
    run(p.parse_args().output)

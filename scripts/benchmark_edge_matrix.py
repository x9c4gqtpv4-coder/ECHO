"""Fixed synthetic edge stress test. Run with PYTHONPATH=src, compare JSON on stdout.

The prior is a perturbed coarse sleeve silhouette shared across materials.
Neither the segmentation model nor material classification is tested here.
Reserve the crossing pose until the compared implementations are frozen.
"""
import argparse
from itertools import product
import json

import numpy as np
from PIL import Image, ImageFilter

MATERIALS = ("woven", "wisps", "strap", "lace")
BACKDROPS = ("plain", "near", "pattern")
# Simplified sleeve axes. A pose can have more than one overlapping segment.
POSES = {
    "relaxed": [(120, 20, 126, 170)],
    "raised": [(45, 150, 214, 37)],
    "bent": [(52, 37, 116, 150), (116, 150, 202, 52)],
    "crossed": [(50, 39, 206, 148), (54, 154, 200, 39)],
}
# Engineering screens fixed before comparison. Never production acceptance.
SCREEN = {"alpha_mae": .05, "detail_mae": .20,
          "black_mae": 10., "gray_mae": 10., "white_mae": 10.}
METRICS = ("miss", "extra", *SCREEN)


def keys(split):
    poses = tuple(POSES)
    if split == "holdout":
        poses = poses[-1:]
    elif split == "development":
        poses = poses[:-1]
    return product(MATERIALS, BACKDROPS, poses)


def fixture(material, environment, pose):
    y, x = np.mgrid[:192, :256].astype(np.float32)
    distance = np.full_like(x, np.inf)
    for x0, y0, x1, y1 in POSES[pose]:
        dx, dy = x1-x0, y1-y0
        t = np.clip(((x-x0)*dx + (y-y0)*dy) / (dx*dx+dy*dy), 0, 1)
        distance = np.minimum(distance, np.hypot(x-x0-t*dx, y-y0-t*dy)-18)
    d = distance
    rough = d < (1.8*np.sin(.082*x+.047*y) - .5)
    prior = Image.fromarray(rough.astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(1.25))
    body = np.clip(.5-d, 0, 1)
    alpha = body
    if material in ("wisps", "strap"):
        # Thin details detach and reconnect to the main sleeve.
        width, opacity = (.94, .71) if material == "wisps" else (1.52, 1.)
        for phase in ((0., 2.1, 4.2) if material == "wisps" else (0.,)):
            offset = 1.7 + 3.5*np.sin(.054*x+.073*y+phase)
            alpha = np.maximum(alpha, opacity*np.clip(width-np.abs(d-offset), 0, 1))
    if material == "lace":
        grid = np.minimum(np.abs(np.sin(.53*x+.44*y)), np.abs(np.sin(.51*x-.41*y)))
        net = .78*np.clip(1.35-2.7*grid, 0, 1)
        alpha = np.maximum(np.clip(-d-.8, 0, 1), net*np.clip(3.4-d, 0, 1))
    detail = np.abs(d) < 1 if material == "woven" else np.abs(alpha-body) > .03
    band = np.abs(d) <= 8
    dark = material in ("wisps", "woven")
    tint = np.array((42, 31, 38) if dark else (219, 215, 205), np.float32)
    fg = tint + (1.7*np.sin(x*.74 + y*.32))[..., None]
    bg = np.full_like(fg, 216 if dark else 48)
    if environment == "near":
        bg[:] = tint + [8., 7., 9.]
    elif environment == "pattern":
        bg += (26*np.where((x//6+y//7) % 2, 1, -1) + 8*np.sin(y*.047))[..., None]
    rgb = np.rint(bg + alpha[..., None]*(fg-bg)).astype(np.uint8)
    return Image.fromarray(rgb), prior, fg, alpha, band, detail


def score(color, alpha, fg, truth, band, detail):
    """Per-pixel coverage error and encoded sRGB error per channel, 0..255."""
    err = alpha-truth
    delta = err[band]
    metrics = {
        "miss": float(np.maximum(-delta, 0).mean()),
        "extra": float(np.maximum(delta, 0).mean()),
        "alpha_mae": float(np.abs(delta).mean()),
        "detail_mae": float(np.abs(err[detail]).mean()),
    }
    premul = color[band]*alpha[band, None] - fg[band]*truth[band, None]
    for name, value in (("black", 0), ("gray", 128), ("white", 255)):
        metrics[name+"_mae"] = float(np.abs(premul-delta[:, None]*value).mean())
    return metrics


def exceeds_screen(metrics):
    return any(metrics[k] > limit for k, limit in SCREEN.items())


def summary(rows):
    flags = sum(r["flagged"] for r in rows)
    return {
        "cases": len(rows),
        "mean": {k: sum(r[k] for r in rows)/len(rows) for k in METRICS},
        "flag_rate": flags / len(rows),
        "failed": sum(r["failed"] for r in rows),
        "failed_unflagged": sum(r["failed"] and not r["flagged"] for r in rows),
        "flagged_within_screen": sum(r["flagged"] and not r["failed"] for r in rows),
    }


def run(split):
    from batch_color import __version__
    from batch_color.edge_detail import cutout_layers

    rows = []
    for material, backdrop, pose in keys(split):
        rgb, prior, fg, truth, band, detail = fixture(material, backdrop, pose)
        (color, mask), report = cutout_layers(rgb, prior)
        metrics = score(np.asarray(color), np.asarray(mask, np.float32)/255, fg, truth, band, detail)
        reasons = report.get("review_reasons", [])
        rows.append({"material": material, "background": backdrop, "pose": pose,
                     "backend": report["projection_backend"], "has_diagnostics": "review_reasons" in report,
                     "review_reasons": reasons, "flagged": bool(reasons),
                     "failed": exceeds_screen(metrics), **metrics})
    return {
        "schema": "echo.synthetic-edge-matrix.v1", "version": __version__, "split": split,
        "scope": "synthetic 256x192 encoded sRGB, rough pose-only prior; excludes segmentation",
        "metrics": "case means in +/-8px band, alpha in [0,1], composites in [0,255]; "
                   "detail uses antialiased rim or added/removed structure",
        "flag": "non-empty review_reasons only; absent diagnostics counted as unflagged",
        "screen_any_above": SCREEN, "accepted": False, "summary": summary(rows),
        "by_background": {k: summary([r for r in rows if r["background"] == k]) for k in BACKDROPS},
        "by_material": {k: summary([r for r in rows if r["material"] == k]) for k in MATERIALS},
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout", "all"), default="development")
    print(json.dumps(run(parser.parse_args().split), indent=2, allow_nan=False))

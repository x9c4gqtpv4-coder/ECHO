"""Compare legacy/HQ on disclosed synthetic ground truth and an optional real crop."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw

from edge_cases import build_cases, alpha_metrics
from batch_color.image_io import load_srgb
from batch_color.color import srgb_to_linear
from batch_color.mask_edges import refine_alpha, load_alpha
from batch_color.mask_edges_cli import save_alpha
from batch_color.mask_edges_hq import HQEdgeConfig, refine_alpha_hq
from batch_color.safety import atomic_json, file_hash


def sheet(rgb, old, new, truth=None, risk=None, control=None):
    panels = [("SOURCE", rgb), ("LEGACY ALPHA", old)]
    if control is not None:
        panels.append(("SAME-SPACE TILED CONTROL", control))
    panels.append(("HQ ALPHA", new))
    if truth is not None:
        panels.append(("ANALYTIC TRUTH", truth))
    if risk is not None:
        panels.append(("RISK, NOT CONFIDENCE", risk))
    images = []
    for name, arr in panels:
        im = Image.fromarray(np.rint(np.clip(arr, 0, 1)*255).astype(np.uint8)).convert("RGB")
        im.thumbnail((384, 600))
        images.append((name, im))
    out = Image.new("RGB", (sum(i.width for _, i in images), max(i.height for _, i in images)+30), "white")
    draw, x = ImageDraw.Draw(out), 0
    for name, im in images:
        draw.text((x+4, 7), name, fill="black")
        out.paste(im, (x, 30))
        x += im.width
    return out


def run(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for case in build_cases():
        started = time.monotonic()
        folder = root/case.name
        folder.mkdir()
        old, _, old_report = refine_alpha(case.rgb, case.trimap)
        if case.mixing_space == "linear":
            control, _, control_report = refine_alpha(srgb_to_linear(case.rgb), case.trimap)
        else:
            control, control_report = old, old_report
        config = HQEdgeConfig(solver_space=case.mixing_space, solver_backend=args.solver_backend,
                              sparse_preconditioner="ichol" if args.solver_backend == "sparse_cf" else "jacobi")
        new, risk, report = refine_alpha_hq(case.rgb, case.trimap, config)
        row = {"case": case.name, "mixing_space": case.mixing_space,
               "trimap_source": "analytic_truth_derived_not_automatic_segmentation",
               "ambiguous_by_construction": case.ambiguous,
               "source_precision": "8-bit canonical RGB (float32 representation)",
               "legacy": {"metrics": alpha_metrics(old, case), "report": old_report},
               "legacy_same_space_control": {"metrics": alpha_metrics(control, case), "report": control_report},
               "hq": {"metrics": alpha_metrics(new, case), "report": report},
               "elapsed_seconds": time.monotonic()-started}
        for name, a in (("truth", case.alpha), ("trimap", case.trimap), ("legacy", old), ("legacy_same_space", control), ("hq", new), ("risk", risk)):
            save_alpha(folder/f"{name}.png", a, bits=16)
        Image.fromarray(np.rint(case.rgb*255).astype(np.uint8)).save(folder/"source.png")
        sheet(case.rgb, old, new, case.alpha, risk, control).save(folder/"comparison.png")
        atomic_json(folder/"report.json", row)
        results.append(row)
        print(json.dumps({"case": case.name, "legacy_mae": row["legacy"]["metrics"]["unknown_mae"],
                          "same_space_control_mae": row["legacy_same_space_control"]["metrics"]["unknown_mae"],
                          "hq_mae": row["hq"]["metrics"]["unknown_mae"], "quality": report["quality_status"]}), flush=True)
    if args.real_source or args.real_trimap:
        if not args.real_source or not args.real_trimap:
            raise ValueError("Both real source and trimap are required")
        im, _ = load_srgb(args.real_source)
        rgb = np.asarray(im, dtype=np.float32)/255
        trimap = load_alpha(args.real_trimap, im.size)
        old, _, before = refine_alpha(rgb, trimap)
        # Real source's original compositing pipeline is unknown: compare explicitly.
        for space in ("srgb", "linear"):
            folder = root/("real_crop_"+space)
            folder.mkdir()
            alpha, risk, report = refine_alpha_hq(rgb, trimap, HQEdgeConfig(
                solver_space=space, solver_backend=args.solver_backend,
                sparse_preconditioner="ichol" if args.solver_backend == "sparse_cf" else "jacobi"))
            report.update({"source_sha256": file_hash(args.real_source), "trimap_sha256": file_hash(args.real_trimap),
                           "independent_truth_available": False, "legacy_diagnostics": before})
            save_alpha(folder/"hq.png", alpha, bits=16)
            save_alpha(folder/"risk.png", risk, bits=16)
            sheet(rgb, old, alpha, risk=risk).save(folder/"comparison.jpg", quality=94)
            atomic_json(folder/"report.json", report)
            print(f"real_crop_{space}: {report['quality_status']}", flush=True)
    summary = {"schema": "echo.complex-edge-benchmark.v1", "status": "review", "accepted": False,
               "synthetic_dimensions": {"width": 320, "height": 192},
               "hq_solver_backend": args.solver_backend,
               "trimap_source": "analytic_truth_derived_oracle_not_automatic_segmentation",
               "fixture_limits": "Mostly shared high-contrast red/blue surfaces; not a real-material diversity benchmark",
               "claims": ["conditional_on_supplied_trimap", "synthetic_cases_not_production_accuracy", "no_automatic_approval"],
               "cases": [{"case": r["case"], "ambiguous": r["ambiguous_by_construction"],
                          "mixing_space": r["mixing_space"], "legacy": r["legacy"]["metrics"],
                          "legacy_same_space_control": r["legacy_same_space_control"]["metrics"],
                          "hq": r["hq"]["metrics"], "quality_status": r["hq"]["report"]["quality_status"],
                          "hq_review_reasons": r["hq"]["report"]["review_reasons"]} for r in results]}
    atomic_json(root/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--real-source")
    p.add_argument("--real-trimap")
    p.add_argument("--solver-backend", choices=("cf", "sparse_cf"), default="cf")
    run(p.parse_args())

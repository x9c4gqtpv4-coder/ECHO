"""Large-bbox/small-unknown controlled experiment, not real-photo mask accuracy."""
import argparse
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from PIL import Image

from batch_color.mask_edges_cli import edge_preview, save_alpha
from batch_color.mask_edges_hq import HQEdgeConfig, refine_alpha_hq
from batch_color.safety import atomic_json


def run(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    height, width = 4800, 3584
    truth = np.empty((height, width), np.float32)
    trimap = np.empty_like(truth)
    rgb = np.empty((height, width, 3), np.float32)
    x = (np.arange(width, dtype=np.float32)-width/2)/1000
    for start in range(0, height, 64):
        y = (np.arange(start, min(start+64, height), dtype=np.float32)-height/2)/2000
        radius = np.hypot(y[:, None], x[None])
        a = np.clip((1-radius)*250, 0, 1)
        t = np.full(radius.shape, .5, np.float32)
        t[radius < .99], t[radius > 1.01] = 1, 0
        truth[start:start+len(y)] = a
        trimap[start:start+len(y)] = t
        mixed = a[..., None]*[.78, .12, .1]+(1-a[..., None])*[.08, .4, .7]
        rgb[start:start+len(y)] = np.rint(mixed*255)/255
    _, _, old = refine_alpha_hq(rgb, trimap, HQEdgeConfig(max_estimated_memory_mb=2048))
    alpha, risk, report = refine_alpha_hq(rgb, trimap, HQEdgeConfig(
        solver_backend="sparse_cf", sparse_preconditioner="ichol", max_estimated_memory_mb=2048))
    u = trimap == .5
    error = np.abs(alpha[u]-truth[u])
    for name, a in (("truth", truth), ("trimap", trimap), ("alpha", alpha), ("risk", risk)):
        save_alpha(root/f"{name}.png", a, bits=16)
    image = Image.fromarray(np.rint(rgb*255).astype(np.uint8))
    edge_preview(image, truth, alpha, risk).save(root/"preview.jpg", quality=94)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report.update({
        "benchmark_schema": "echo.large-controlled-edge.v1", "synthetic_truth_available": True,
        "mixing_space": "encoded_srgb", "source_precision": "8bit_quantized",
        "trimap_source": "analytic_truth_oracle", "automatic_segmentation_evaluated": False,
        "unknown_mae": float(error.mean()), "unknown_p95": float(np.quantile(error, .95)),
        "unknown_max": float(error.max()), "upstream_cf_admission": old,
        "known_constraints_conflicting_with_truth": int(np.count_nonzero(trimap[~u]!=truth[~u])),
        "end_to_end_seconds": round(time.monotonic()-started, 3),
        "measured_process_peak_rss_bytes": int(peak if platform.system() == "Darwin" else peak*1024),
        "rss_scope": "this_process_high_water_including_fixture_generation_both_paths_and_artifacts",
        "claims": ["large_bbox_small_unknown_controlled_experiment", "not_real_photo_accuracy", "not_production_approval"],
    })
    atomic_json(root/"report.json", report)
    print(json.dumps({k: report[k] for k in ("quality_status", "unknown_pixels", "unresolved_pixels", "unknown_mae",
                                           "known_pixels_changed", "end_to_end_seconds", "measured_process_peak_rss_bytes")}))
    return 3 if report["quality_status"] == "blocked" else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    raise SystemExit(run(p.parse_args()))

"""Opt-in full-resolution resource experiment; never publishes a color-corrected image.

Use a separate process so ru_maxrss is an attributable process high-water mark.
The automatic prior is not independent edge ground truth. No implicit resize,
fallback, overwrite or model download is performed.
"""
import argparse
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np

from batch_color.image_io import load_srgb
from batch_color.mask_edges import canonical_pixel_hash, load_alpha, make_trimap
from batch_color.mask_edges_cli import edge_preview, save_alpha
from batch_color.mask_edges_hq import HQEdgeConfig, refine_alpha_hq
from batch_color.safety import atomic_json, file_hash
from batch_color.transaction import ArtifactTransaction


def run(args):
    started = time.monotonic()
    hashes = {p: file_hash(p) for p in (args.input, args.prior)}
    image, _ = load_srgb(args.input)
    prior = load_alpha(args.prior, image.size)
    trimap = make_trimap(prior, band=args.band)
    rgb = np.asarray(image, np.float32)/255
    out = Path(args.output)
    outputs = {"alpha16": out/"foreground16.png", "risk": out/"risk16.png",
               "trimap": out/"trimap.png", "preview": out/"preview.jpg", "report": out/"report.json"}
    with ArtifactTransaction(outputs, inputs=[args.input, args.prior], overwrite=False) as tx:
        # Upstream complete-ROI admission baseline. On large component bboxes this
        # blocks before allocating the large sparse CF matrix; it is not a full solve.
        _, _, admission = refine_alpha_hq(rgb, trimap, HQEdgeConfig(max_estimated_memory_mb=args.memory_mb))
        alpha, risk, report = refine_alpha_hq(rgb, trimap, HQEdgeConfig(
            solver_backend="sparse_cf", solver_space=args.solver_space,
            sparse_preconditioner="ichol",
            max_unknown_pixels=args.max_unknown_pixels,
            max_solve_unknown_pixels=args.max_unknown_pixels*2,
            maxiter=args.maxiter,
            max_estimated_memory_mb=args.memory_mb))
        save_alpha(tx.staged["alpha16"], alpha, bits=16)
        save_alpha(tx.staged["risk"], risk, bits=16)
        save_alpha(tx.staged["trimap"], trimap)
        edge_preview(image, prior, alpha, risk).save(tx.staged["preview"], quality=94)
        if any(file_hash(p) != digest for p, digest in hashes.items()):
            raise RuntimeError("Benchmark input changed during execution")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report.update({
            "benchmark_schema": "echo.sparse-edge-resource-benchmark.v1",
            "independent_truth_available": False,
            "trimap_origin": "existing_automatic_prior_plus_band_not_human_verified",
            "source_pixel_sha256": canonical_pixel_hash(image), "input_sha256": hashes,
            "upstream_cf_admission": admission, "end_to_end_seconds": round(time.monotonic()-started, 3),
            "measured_process_peak_rss_bytes": int(peak if platform.system() == "Darwin" else peak*1024),
            "rss_scope": "this_process_high_water_mark_including_image_io_both_paths_and_optional_JIT",
            "artifacts": tx.artifact_records(), "approved_by_human": False,
        })
        atomic_json(tx.staged["report"], report)
        tx.commit()
    print(json.dumps({key: report[key] for key in (
        "quality_status", "unknown_pixels", "unresolved_pixels", "known_pixels_changed",
        "end_to_end_seconds", "measured_process_peak_rss_bytes")}), flush=True)
    return 3 if report["quality_status"] == "blocked" else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--prior", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--band", type=int, default=8)
    p.add_argument("--memory-mb", type=int, default=2048)
    p.add_argument("--max-unknown-pixels", type=int, default=1_000_000)
    p.add_argument("--maxiter", type=int, default=2500)
    p.add_argument("--solver-space", choices=("srgb", "linear"), default="srgb")
    raise SystemExit(run(p.parse_args()))

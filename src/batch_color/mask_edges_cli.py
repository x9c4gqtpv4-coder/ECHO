"""Transactional, image-bound mask repair artifacts. Never publishes approved images."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from batch_color.image_io import load_srgb
from batch_color.mask_edges import (EdgeConfig, canonical_pixel_hash, load_alpha,
                                    make_trimap, refine_alpha, checked_alpha)
from batch_color.safety import atomic_json, file_hash
from batch_color.transaction import ArtifactTransaction


def register_parser(commands):
    p = commands.add_parser("mask-refine", help="原分辨率 CPU 蒙版精修；输出必须复核，不改变调色逻辑")
    p.add_argument("--input", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prior", help="白色=前景的 8/16-bit 灰度 PNG 粗蒙版")
    source.add_argument("--trimap", help="黑=背景、白=前景、其他灰度=未知；必须与原图同尺寸")
    source.add_argument("--vision", action="store_true", help="使用本机 Vision 生成人物粗蒙版")
    p.add_argument("--sure-foreground", help="黑底白笔：确定前景；允许纠正漏选")
    p.add_argument("--sure-background", help="黑底白笔：确定背景；允许纠正孔洞/多选")
    p.add_argument("--unknown", help="黑底白笔：重新估计的区域")
    p.add_argument("--band", type=int, default=8, help="未知带半径，单位为原图像素")
    p.add_argument("--quality", choices=("balanced", "high"), default="balanced",
                   help="balanced 保留兼容分块模式；high 使用完整未知域精修和稳定性检查")
    p.add_argument("--solver-space", choices=("srgb", "linear"), default="srgb",
                   help="high 求解假设：已编码 sRGB 或线性光混合；不会自动猜测")
    p.add_argument("--solver-backend", choices=("cf", "sparse_cf"), default="cf",
                   help="仅 high：cf 为完整 ROI 对照，sparse_cf 为全局未知变量稀疏求解；不自动降级")
    p.add_argument("--context", type=int, help="求解上下文半径；不改变已知前景/背景")
    p.add_argument("--max-context", type=int, help="上下文扩展上限；失败不会偷偷缩图")
    p.add_argument("--maxiter", type=int, help="迭代次数上限")
    p.add_argument("--memory-mb", type=int, help="仅 high：保守工作集准入预算，不是进程内存硬限额")
    p.add_argument("--max-unknown-pixels", type=int,
                   help="仅 high+sparse_cf：每域未知像素上限；两次稳定性求解累计预算为此值两倍")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    return p


def save_alpha(path, alpha, *, bits=8):
    if bits not in (8, 16):
        raise ValueError("Alpha output precision must be 8 or 16 bit")
    alpha = checked_alpha(alpha, np.asarray(alpha).shape, "output alpha")
    maximum = 65535 if bits == 16 else 255
    a = np.rint(np.clip(alpha, 0, 1)*maximum).astype(np.uint16 if bits == 16 else np.uint8)
    Image.fromarray(a).save(path, format="PNG")
    with Image.open(path) as check:
        if not np.array_equal(np.asarray(check), a):
            raise ValueError("Alpha PNG roundtrip failed")


def edge_preview(image, prior, alpha, risk):
    """No smoothing of source pixels: only this labeled diagnostic is downsampled."""
    columns = []
    for name, a in (("SOURCE", None), ("PRIOR (PROPOSAL)", prior), ("REFINED (REVIEW)", alpha), ("RISK (NOT CONFIDENCE)", risk)):
        preview = image.copy() if a is None else Image.fromarray(np.rint(np.clip(a, 0, 1)*255).astype(np.uint8)).convert("RGB")
        preview.thumbnail((480, 640))
        columns.append((name, preview))
    width = sum(im.width for _, im in columns)
    height = max(im.height for _, im in columns)
    canvas = Image.new("RGB", (width, height+32), "white")
    draw, x = ImageDraw.Draw(canvas), 0
    for name, im in columns:
        draw.text((x+6, 8), name, fill="black")
        canvas.paste(im, (x, 32))
        x += im.width
    return canvas


def run_mask_refine(args):
    # Reject incompatible settings before decoding source files or allocating masks.
    quality = getattr(args, "quality", "balanced")
    space = getattr(args, "solver_space", "srgb")
    backend = getattr(args, "solver_backend", "cf")
    settings = {key: getattr(args, key) for key in ("context", "max_context", "maxiter")
                if getattr(args, key, None) is not None}
    if quality == "high":
        from batch_color.mask_edges_hq import HQEdgeConfig, refine_alpha_hq
        if getattr(args, "max_unknown_pixels", None) is not None:
            if backend != "sparse_cf":
                raise ValueError("--max-unknown-pixels requires --solver-backend sparse_cf")
            settings["max_unknown_pixels"] = args.max_unknown_pixels
            settings["max_solve_unknown_pixels"] = args.max_unknown_pixels*2
        if getattr(args, "memory_mb", None) is not None:
            settings["max_estimated_memory_mb"] = args.memory_mb
        config = HQEdgeConfig(solver_space=space, solver_backend=backend,
                              sparse_preconditioner="ichol" if backend == "sparse_cf" else "jacobi", **settings)
        config.validate()
        estimator = refine_alpha_hq
    elif quality == "balanced":
        if space != "srgb" or backend != "cf" or getattr(args, "memory_mb", None) is not None or getattr(args, "max_unknown_pixels", None) is not None:
            raise ValueError("--solver-space linear, --solver-backend sparse_cf and --memory-mb require --quality high")
        config = EdgeConfig(band=args.band, **settings)
        config.validate()
        estimator = refine_alpha
    else:
        raise ValueError("Unsupported mask refinement quality")
    selected_paths = [args.input, args.prior, args.trimap,
                      args.sure_foreground, args.sure_background, args.unknown]
    input_hashes = {str(Path(p).absolute()): file_hash(p) for p in selected_paths if p}
    image, _ = load_srgb(Path(args.input))
    inputs = [Path(args.input)]
    marks = {}
    for key in ("sure_foreground", "sure_background", "unknown"):
        path = getattr(args, key, None)
        if path:
            inputs.append(Path(path))
            marks[key] = load_alpha(path, image.size)
    if args.trimap:
        if marks:
            raise ValueError("Use either a complete trimap or prior+correction marks, not both")
        inputs.append(Path(args.trimap))
        prior = trimap = load_alpha(args.trimap, image.size)
        origin = "supplied_trimap_unverified"
    else:
        if args.vision:
            from batch_color.masking import resolve_background_mask
            result = resolve_background_mask(Path(args.input), image.size, backend="vision", canonical_image=image)
            if result.background_mask is None:
                raise ValueError("Vision did not return a foreground proposal")
            prior = 1 - np.asarray(result.background_mask, dtype=np.float32)/255
            origin = "native_vision_proposal"
        else:
            inputs.append(Path(args.prior))
            prior = load_alpha(args.prior, image.size)
            origin = "supplied_prior_proposal"
        trimap = make_trimap(prior, band=args.band, **marks)
    out = Path(args.output_dir)
    outputs = {"alpha": out / "foreground.png", "alpha16": out / "foreground16.png",
               "background": out / "background.png", "trimap": out / "trimap.png",
               "risk": out / "risk.png", "preview": out / "preview.jpg",
               "report": out / "mask-report.json"}
    # Reserve outputs BEFORE the expensive solver. Original files are never destinations.
    with ArtifactTransaction(outputs, inputs=inputs, overwrite=args.overwrite) as tx:
        alpha, risk, report = estimator(np.asarray(image, dtype=np.float32)/255, trimap, config)
        save_alpha(tx.staged["alpha"], alpha)
        save_alpha(tx.staged["alpha16"], alpha, bits=16)
        save_alpha(tx.staged["background"], 1-alpha)
        save_alpha(tx.staged["trimap"], trimap)
        save_alpha(tx.staged["risk"], risk)
        edge_preview(image, prior, alpha, risk).save(tx.staged["preview"], quality=92)
        if any(file_hash(p) != digest for p, digest in input_hashes.items()):
            raise RuntimeError("A mask-refinement input changed during processing")
        report.update({"source_pixel_sha256": canonical_pixel_hash(image),
                       "inputs": [{"path": str(p.absolute()), "sha256": file_hash(p)} for p in inputs],
                       "proposal_origin": origin, "has_correction_marks": bool(marks), "quality_preset": quality,
                       "approved_by_human": False, "artifacts": tx.artifact_records()})
        atomic_json(tx.staged["report"], report)
        tx.commit()
    print(f"Mask refinement: {report['quality_status'].upper()} (not approved)")
    print(f"Unresolved pixels: {report['unresolved_pixels']}; report: {outputs['report']}")
    return 3 if report["quality_status"] == "blocked" else 0


def package_inputs(report_path):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema") not in ("echo.mask-edges.v1", "echo.mask-edges.v2") or not isinstance(report.get("artifacts"), dict):
        raise ValueError("Unsupported mask package")
    required = {"alpha", "alpha16", "background", "trimap", "risk", "preview"}
    if set(report["artifacts"]) != required:
        raise ValueError("Incomplete mask package artifacts")
    records = report["artifacts"].values()
    if any(not isinstance(r, dict) or not isinstance(r.get("path"), str)
           or not isinstance(r.get("sha256"), str) for r in records):
        raise ValueError("Invalid mask package artifact records")
    return [str(report_path), *[r["path"] for r in report["artifacts"].values()]]


def load_bound_alpha(report_path, image):
    """Safe package consumer: refuse edited artifacts, a different image or blocked solve.

    Numerical success is still only a review candidate, not human approval.
    """
    package_inputs(report_path)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if (report.get("schema") not in ("echo.mask-edges.v1", "echo.mask-edges.v2") or report.get("quality_status") != "review"
            or report.get("status") != "review" or report.get("accepted") is not False
            or report.get("unresolved_pixels") != 0 or report.get("known_pixels_changed") != 0
            or report.get("patch_errors") != []):
        raise ValueError("Mask package is unsupported or blocked")
    if report.get("source_pixel_sha256") != canonical_pixel_hash(image):
        raise ValueError("Mask package belongs to a different image; rerun/correct for this pose")
    for record in report["artifacts"].values():
        if file_hash(Path(record["path"])) != record["sha256"]:
            raise ValueError("Mask package artifact hash mismatch")
    return load_alpha(report["artifacts"]["alpha16"]["path"], image.size)

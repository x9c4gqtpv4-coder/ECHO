"""Explicit paired-surface CLI; no automatic mask or indoor-path fallback."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path

from PIL import Image

from batch_color import __version__
from batch_color.encoding import inspect_encoding
from batch_color.image_io import load_srgb, save_srgb
from batch_color.outdoor import OutdoorAnchor, OutdoorRegion, match_outdoor, validate_workload
from batch_color.preview import save_comparison
from batch_color.safety import atomic_json, file_hash, validate_artifact_paths, validate_master_path
from batch_color.transaction import ArtifactTransaction


MAX_EVIDENCE_BYTES = 512 * 1024


def register_parser(commands):
    parser = commands.add_parser(
        "outdoor-match", help="显式成对材质取样的户外追色；不自动猜蒙版，不改变 A0"
    )
    for name in ("input", "reference", "evidence", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--report")
    parser.add_argument("--preview")
    parser.add_argument("--protected-mask", help="原尺寸 8 位灰度保护蒙版；白色不修改")
    parser.add_argument("--strength", type=float, default=.85)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-quality-exit", action="store_true")
    return parser


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate evidence JSON key: {key}")
        result[key] = value
    return result


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite evidence JSON number")
    return number


def _reject_constant(value):
    raise ValueError(f"Non-finite evidence JSON constant: {value}")


def _fields(value, required, label):
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{label} must contain exactly: {', '.join(sorted(required))}")


def _path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every evidence mask path must be a nonempty string")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _read_evidence(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_EVIDENCE_BYTES + 1)
    if len(raw) > MAX_EVIDENCE_BYTES:
        raise ValueError("Outdoor evidence JSON exceeds 512 KiB")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                          parse_float=_finite_float, parse_constant=_reject_constant)
    except (UnicodeError, RecursionError) as error:
        raise ValueError("Invalid UTF-8 or excessively nested evidence JSON") from error
    _fields(data, {"schema_version", "regions"}, "Outdoor evidence")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Outdoor evidence schema_version must be integer 1")
    regions = data["regions"]
    if not isinstance(regions, list) or not 1 <= len(regions) <= 2:
        raise ValueError("Outdoor evidence requires one or two regions")
    names, paths = set(), []
    for region in regions:
        _fields(region, {"name", "source_mask", "reference_mask", "anchors"}, "Region")
        name = region["name"]
        if not isinstance(name, str) or name not in {"background", "person"} or name in names:
            raise ValueError("Regions must have distinct background/person names")
        names.add(name)
        for key in ("source_mask", "reference_mask"):
            region[key] = _path(region[key], path.parent)
            paths.append(region[key])
        anchors = region["anchors"]
        if not isinstance(anchors, list) or not 1 <= len(anchors) <= 16:
            raise ValueError("Every region requires 1..16 paired anchors")
        anchor_names = set()
        for anchor in anchors:
            _fields(anchor, {"name", "source_mask", "reference_mask", "evidence"}, "Anchor")
            name = anchor["name"]
            if not isinstance(name, str) or not name.strip() or name in anchor_names:
                raise ValueError("Anchors need unique nonempty names within each region")
            anchor_names.add(name)
            if anchor["evidence"] != "user_paired_surface":
                raise ValueError("Each anchor requires evidence='user_paired_surface'")
            for key in ("source_mask", "reference_mask"):
                anchor[key] = _path(anchor[key], path.parent)
                paths.append(anchor[key])
    return regions, paths


def _load_strict_mask(path, size):
    with Image.open(path) as opened:
        inspect_encoding(path, opened)
        if (opened.mode != "L" or opened.size != size
                or getattr(opened, "n_frames", 1) != 1
                or int(opened.getexif().get(274, 1)) != 1
                or "transparency" in opened.info):
            raise ValueError(f"Mask must be exact-size, single-frame, unrotated 8-bit L: {path}")
        opened.load()
        return opened.copy()


def _header_size(path):
    """Read dimensions only; estimate canonical rotation before any pixel decode."""
    with Image.open(path) as opened:
        width, height = opened.size
        if int(opened.getexif().get(274, 1)) in {5, 6, 7, 8}:
            width, height = height, width
        return width, height


def run_outdoor_match(args):
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 1:
        raise ValueError("strength must be finite in [0,1]")
    evidence_path = Path(args.evidence).resolve()
    # The JSON itself is an input, including when outputs alias a mask it names.
    initial_hashes = {str(evidence_path): file_hash(evidence_path)}
    records, mask_paths = _read_evidence(evidence_path)
    inputs = [Path(args.input).resolve(), Path(args.reference).resolve(), evidence_path, *mask_paths]
    if args.protected_mask:
        inputs.append(Path(args.protected_mask).resolve())
    for path in inputs:
        if str(path) not in initial_hashes:
            initial_hashes[str(path)] = file_hash(path)

    outputs = {"candidate": Path(args.output),
               "report": Path(args.report or (str(args.output) + ".report.json"))}
    if args.preview:
        outputs["preview"] = Path(args.preview)
        if outputs["preview"].suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            raise ValueError("Preview must be JPEG, PNG or TIFF")
    if outputs["report"].suffix.lower() != ".json":
        raise ValueError("Outdoor report must have a .json extension")
    validate_master_path(outputs["candidate"])
    validate_artifact_paths(inputs, outputs.values(), overwrite=args.overwrite)

    source_size, reference_size = _header_size(inputs[0]), _header_size(inputs[1])
    resource_preflight = validate_workload(
        source_size, reference_size, len(records),
        sum(len(row["anchors"]) for row in records),
    )
    if args.preview:
        widths = [max(1, round(size[0] * 760 / size[1]))
                  for size in (source_size, source_size, reference_size)]
        if (sum(widths) + 24) * 814 > 16_000_000:
            raise ValueError("Comparison preview would exceed 16 megapixels; omit --preview for this aspect ratio")
    source, source_info = load_srgb(inputs[0])
    reference, reference_info = load_srgb(inputs[1])
    regions = tuple(
        OutdoorRegion(
            row["name"], _load_strict_mask(row["source_mask"], source.size),
            _load_strict_mask(row["reference_mask"], reference.size),
            tuple(OutdoorAnchor(anchor["name"],
                                _load_strict_mask(anchor["source_mask"], source.size),
                                _load_strict_mask(anchor["reference_mask"], reference.size),
                                anchor["evidence"]) for anchor in row["anchors"]),
        ) for row in records
    )
    protected = None if not args.protected_mask else _load_strict_mask(inputs[-1], source.size)
    with ArtifactTransaction(outputs, inputs=inputs, overwrite=args.overwrite) as transaction:
        corrected, report = match_outdoor(source, reference, regions=regions,
                                           protected_mask=protected, strength=args.strength)
        verification = save_srgb(corrected, transaction.staged["candidate"])
        if args.preview:
            save_comparison(source, corrected, reference, transaction.staged["preview"])
        if any(file_hash(path) != digest for path, digest in initial_hashes.items()):
            raise RuntimeError("An outdoor input changed during processing; publication refused")
        report.update({
            "engine_version": __version__,
            "engine_source_sha256": file_hash(Path(__file__).with_name("outdoor.py")),
            "adapter_source_sha256": file_hash(__file__),
            "input_hashes": initial_hashes,
            "source_info": asdict(source_info), "reference_info": asdict(reference_info),
            "evidence_path": str(evidence_path),
            "mask_origin": "external_user_supplied_alignment_unverified",
            "protected_mask": str(inputs[-1]) if args.protected_mask else None,
            "export_verification": verification,
            "artifacts": transaction.artifact_records(),
            "publication": "staged-validated-report-last",
            "approved_by_human": False,
            "input_header_resource_preflight": resource_preflight,
        })
        atomic_json(transaction.staged["report"], report)
        transaction.commit()
    print(f"Outdoor candidate: {outputs['candidate']} ({report['quality_status']}, not approved)")
    print(f"Report: {outputs['report']}")
    return 3 if args.strict_quality_exit else 0

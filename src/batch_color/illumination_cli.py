"""Explicit, hash-bound CLI for optional illumination and same-person residuals.

The source/target sample values are user-declared linear sRGB measurements.
Binding a target file verifies its identity, not the truth of those values,
subject identity, sample correspondence, or mask alignment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import stat

import numpy as np

from batch_color import __version__
from batch_color.image_io_high_precision import load_high_precision, save_high_precision
from batch_color.illumination_field import (
    SpatialAnchor, apply_illumination_field, fit_illumination_field,
    plan_uniform_skin_correction,
)
from batch_color.outdoor_cli import _load_strict_mask
from batch_color.safety import atomic_json, file_hash, validate_artifact_paths, validate_master_path
from batch_color.transaction import ArtifactTransaction


def register_parser(commands):
    parser = commands.add_parser(
        'illumination-match',
        help='显式证据约束的空间光色/同人肤色补偿；16 位候选输出，不改变 A0',
    )
    for name in ('input', 'output', 'evidence', 'edit-mask'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--protected-mask')
    parser.add_argument('--report')
    parser.add_argument('--strength', type=float, default=.8)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--strict-quality-exit', action='store_true')
    return parser


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate evidence JSON key: {key}')
        result[key] = value
    return result


def _number(value):
    if type(value) not in (int, float, str):
        raise ValueError('Evidence numbers must be finite numeric values')
    try:
        value = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError('Invalid evidence number') from error
    if not math.isfinite(value):
        raise ValueError('Non-finite evidence number')
    return value


def _reject_constant(value):
    raise ValueError(f'Non-finite evidence JSON constant: {value}')


def _fields(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f'{label} must contain exactly: {", ".join(sorted(expected))}')


def _digest(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('Evidence hashes must be 64 lowercase hexadecimal SHA256 characters')
    return value


def _rgb(value):
    if not isinstance(value, list) or len(value) != 3 or any(type(v) not in (int, float) for v in value):
        raise ValueError('Sample RGB must be a three-element numeric linear_srgb array')
    return tuple(_number(v) for v in value)


def _input_path(value, base=None):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('Input path must be nonempty')
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = base/path
    if path.is_symlink():
        raise ValueError(f'Symlink inputs are not permitted for bound evidence: {path}')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Input must be a regular file: {path}')
    if info.st_size > 256*1024**2:
        raise ValueError('Bound input exceeds the 256 MiB encoded file limit')
    return path.resolve()


def _read_evidence(path):
    with path.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('Illumination evidence exceeds 64 KiB')
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_object,
                          parse_float=_number, parse_constant=_reject_constant)
    except (UnicodeError, RecursionError) as error:
        raise ValueError('Invalid UTF-8 or excessive JSON nesting') from error
    if not isinstance(data, dict):
        raise ValueError('Illumination evidence must be an object')
    common = {'schema_version', 'kind', 'color_space', 'source_sha256', 'target_evidence'}
    kind = data.get('kind')
    if kind == 'spatial':
        _fields(data, common | {'anchors'}, 'Spatial evidence')
    elif kind == 'uniform_skin':
        _fields(data, common | {'source_rgb', 'target_rgb', 'evidence'}, 'Skin evidence')
    else:
        raise ValueError('Evidence kind must be spatial or uniform_skin')
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('Evidence schema_version must be integer 1')
    if data['color_space'] != 'linear_srgb':
        raise ValueError('Sample measurements must explicitly use linear_srgb')
    _digest(data['source_sha256'])
    _fields(data['target_evidence'], {'path', 'sha256'}, 'Target evidence')
    _digest(data['target_evidence']['sha256'])
    target_path = _input_path(data['target_evidence']['path'], path.parent)
    if kind == 'uniform_skin':
        if data['evidence'] != 'confirmed_same_subject_skin':
            raise ValueError('Skin residual requires confirmed_same_subject_skin declaration')
        field = plan_uniform_skin_correction(
            _rgb(data['source_rgb']), _rgb(data['target_rgb']), same_subject_confirmed=True,
        )
    else:
        anchors = data['anchors']
        if not isinstance(anchors, list) or not 3 <= len(anchors) <= 64:
            raise ValueError('Spatial evidence needs 3..64 paired anchors')
        samples = []
        for item in anchors:
            _fields(item, {'x', 'y', 'source_rgb', 'target_rgb', 'evidence'}, 'Spatial anchor')
            if item['evidence'] != 'user_paired_surface':
                raise ValueError('Spatial anchor requires user_paired_surface declaration')
            if type(item['x']) not in (int, float) or type(item['y']) not in (int, float):
                raise ValueError('Spatial coordinates must be numeric')
            samples.append(SpatialAnchor(_number(item['x']), _number(item['y']),
                                         _rgb(item['source_rgb']), _rgb(item['target_rgb']),
                                         item['evidence']))
        field = fit_illumination_field(samples)
    return data, target_path, field


def run_illumination_match(args):
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 1:
        raise ValueError('strength must be finite in [0,1]')
    source_path = _input_path(args.input)
    evidence_path = _input_path(args.evidence)
    edit_path = _input_path(args.edit_mask)
    initial_hashes = {str(evidence_path): file_hash(evidence_path)}
    data, target_path, field = _read_evidence(evidence_path)
    protected_path = _input_path(args.protected_mask) if args.protected_mask else None
    inputs = [source_path, evidence_path, edit_path, target_path]
    if protected_path is not None:
        inputs.append(protected_path)
    for path in inputs:
        initial_hashes.setdefault(str(path), file_hash(path))
    if initial_hashes[str(source_path)] != data['source_sha256']:
        raise ValueError('Source SHA256 differs from the evidence binding')
    if initial_hashes[str(target_path)] != data['target_evidence']['sha256']:
        raise ValueError('Target evidence SHA256 differs from the evidence binding')
    outputs = {'candidate': Path(args.output),
               'report': Path(args.report or str(args.output)+'.report.json')}
    validate_master_path(outputs['candidate'])
    if outputs['report'].suffix.lower() != '.json':
        raise ValueError('Illumination report must have a .json extension')
    validate_artifact_paths(inputs, outputs.values(), overwrite=args.overwrite)
    source = load_high_precision(source_path)
    size = (source.rgb.shape[1], source.rgb.shape[0])
    mask = np.asarray(_load_strict_mask(edit_path, size), dtype=np.float32)/255.
    protected = None if protected_path is None else np.asarray(
        _load_strict_mask(protected_path, size), dtype=np.float32)/255.
    with ArtifactTransaction(outputs, inputs=inputs, overwrite=args.overwrite) as transaction:
        corrected, report = apply_illumination_field(
            source.rgb, mask, field, protected_mask=protected, strength=args.strength,
        )
        verification = save_high_precision(corrected, transaction.staged['candidate'], bit_depth=16)
        verification['path'] = str(transaction.outputs['candidate'])
        if any(file_hash(path) != digest for path, digest in initial_hashes.items()):
            raise RuntimeError('A bound input changed during rendering; publication refused')
        report.update({
            'status': 'review', 'accepted': False, 'approved_by_human': False,
            'engine_version': __version__,
            'engine_source_sha256': file_hash(Path(__file__).with_name('illumination_field.py')),
            'adapter_source_sha256': file_hash(__file__), 'input_hashes': initial_hashes,
            'source_info': source.metadata, 'source_binding_verified': True,
            'target_evidence_binding_verified': True,
            'sample_values_recomputed_from_images': False,
            'evidence_scope': 'user-declared linear sRGB paired samples; target file identity verified, semantic correspondence unverified',
            'mask_origin': 'external user-supplied coverage; alignment and semantic correctness unverified',
            'evidence_path': str(evidence_path), 'export_verification': verification,
            'artifacts': transaction.artifact_records(), 'publication': 'staged-validated-report-last',
        })
        atomic_json(transaction.staged['report'], report)
        transaction.commit()
    print(f"Illumination candidate: {outputs['candidate']} ({report['quality_status']}, not approved)")
    print(f"Report: {outputs['report']}")
    return 3 if args.strict_quality_exit else 0

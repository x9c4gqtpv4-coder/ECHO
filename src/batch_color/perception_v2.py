"""Opt-in region evidence and constrained original-resolution edge refinement.

The stable A0 does not import this module. Semantic confidence selects support;
it never becomes colour opacity. Guided boundary estimates are not optical
matting truth. Every result remains a candidate requiring review.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .image_io import make_proxy
from .mask_edges import checked_alpha, checked_rgb
from .masking import vision_person_mask
from .parsing import mediapipe_multiclass
from .pose import PoseEvidence, PosePoint, vision_pose_evidence
from .semantic import _face_feature_protection, _pose_geometry


@dataclass(frozen=True)
class PerceptionResult:
    masks: dict[str, np.ndarray]
    diagnostics: dict[str, object]


_EVIDENCE_KEYS = frozenset({"person", "background", "face_skin", "body_skin",
                            "garment", "hair", "accessories", "protected_features"})
_PARTS = ("forehead", "left_cheek", "right_cheek", "neck", "arms", "hands")


def _resize(a, size, *, nearest=False):
    if (a.shape[1], a.shape[0]) == size:
        return np.asarray(a, dtype=np.float32).copy()
    return np.asarray(Image.fromarray(np.asarray(a, dtype=np.float32), mode="F").resize(
        size, Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR),
        dtype=np.float32).copy()


def _ndimage():
    try:
        from scipy import ndimage
    except ImportError as error:
        raise RuntimeError("Precise perception requires the optional scipy dependency") from error
    return ndimage


def refine_person_boundary(rgb, prior, *, radius=8, epsilon=.0004):
    """Guided estimate confined to a narrow band; known exterior stays exact.

    Uses original-resolution image detail and two box-filter passes. This is a
    fast proposal, not closed-form matting or a proof of semantic alignment.
    """
    rgb = checked_rgb(rgb)
    prior = checked_alpha(prior, rgb.shape[:2], "person prior")
    if type(radius) is not int or not 1 <= radius <= 32:
        raise ValueError("radius must be an integer in 1..32")
    if not isinstance(epsilon, (float, int)) or not np.isfinite(epsilon) or not 1e-6 <= epsilon <= .01:
        raise ValueError("epsilon must be in 1e-6..0.01")
    if prior.size > 32_000_000:
        raise ValueError("Perception exceeds the 32 megapixel admission limit")
    nd = _ndimage()
    hard = prior >= .5
    hi = nd.maximum_filter(hard, size=2 * radius + 1, mode="nearest")
    lo = nd.minimum_filter(hard, size=2 * radius + 1, mode="nearest")
    unknown = (hi != lo) | ((prior > .01) & (prior < .99))
    result = prior.copy()
    # Strips include both filter halos, so output does not depend on tile seams.
    size = 2 * radius + 1
    for y0 in range(0, prior.shape[0], 256):
        y1 = min(y0 + 256, prior.shape[0])
        if not np.any(unknown[y0:y1]):
            continue
        a0, a1 = max(0, y0 - 2 * radius), min(prior.shape[0], y1 + 2 * radius)
        guide = np.sum(rgb[a0:a1] * np.array([.2126, .7152, .0722], np.float32), axis=2)
        p = prior[a0:a1]
        mean_i = nd.uniform_filter(guide, size=size, mode="nearest")
        mean_p = nd.uniform_filter(p, size=size, mode="nearest")
        covariance = nd.uniform_filter(guide * p, size=size, mode="nearest") - mean_i * mean_p
        variance = np.maximum(0, nd.uniform_filter(guide * guide, size=size, mode="nearest") - mean_i * mean_i)
        slope = covariance / (variance + epsilon)
        intercept = mean_p - slope * mean_i
        q = nd.uniform_filter(slope, size=size, mode="nearest") * guide + nd.uniform_filter(intercept, size=size, mode="nearest")
        q = np.clip(q[y0-a0:y1-a0], 0, 1)
        # Limit how far a weak segmentation can move from its original proposal.
        q = np.clip(q, np.maximum(0, prior[y0:y1] - .4), np.minimum(1, prior[y0:y1] + .4))
        result[y0:y1] = np.where(unknown[y0:y1], q, prior[y0:y1])
    return result, {
        "method": "constrained_original_resolution_guided_boundary",
        "physical_alpha_verified": False, "semantic_alignment_verified": False,
        "unknown_pixels": int(unknown.sum()),
        "known_pixels_changed": int(np.count_nonzero(result[~unknown] != prior[~unknown])),
        "max_proposal_change": float(np.max(np.abs(result-prior))),
        "radius": radius, "epsilon": epsilon,
    }


def _authorized(probability, competing, person, protected):
    """Grow only within semantic support from confident seeds, then uniformize."""
    nd = _ndimage()
    allowed = (probability >= .35) & (probability - competing >= .08)
    allowed &= (person >= .8) & ~protected
    seeds = (probability >= .65) & allowed
    if not np.any(seeds):
        return np.zeros_like(probability)
    support = nd.binary_propagation(seeds, mask=allowed)
    labels, count = nd.label(support)
    if count:
        areas = np.bincount(labels.ravel())
        support &= areas[labels] >= 16
    # Edge feather is geometric. Confidence variation inside support disappears.
    distance = nd.distance_transform_edt(support)
    return np.minimum(distance / 2., 1.).astype(np.float32)


def _validate_pose(pose):
    if pose is None:
        return
    if (not isinstance(pose, PoseEvidence) or type(pose.width) is not int
            or type(pose.height) is not int or min(pose.width, pose.height) < 1):
        raise ValueError("Pose evidence requires finite positive integer dimensions")
    for face in pose.faces:
        if not isinstance(face, dict):
            raise ValueError("Face evidence must be a mapping")
        landmarks = face.get("landmarks", {})
        if not isinstance(landmarks, dict):
            continue  # Missing geometry disables face authority below.
        for name in ("leftEye", "rightEye", "leftEyebrow", "rightEyebrow", "outerLips", "innerLips"):
            points = landmarks.get(name, [])
            if not isinstance(points, (list, tuple)):
                raise ValueError("Face landmarks must be point sequences")
            for point in points:
                try:
                    xy = np.array([point["x"], point["y"]], float)
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Malformed face landmark evidence") from None
                if not np.all(np.isfinite(xy)):
                    raise ValueError("Non-finite face landmark evidence")
    for record in (*pose.bodies, *pose.hands):
        if not isinstance(record, dict):
            raise ValueError("Body and hand evidence must be mappings")
        for point in record.values():
            if not isinstance(point, PosePoint):
                raise ValueError("Body and hand landmarks must be PosePoint values")
            values = np.array([point.x, point.y, point.confidence], float)
            if not np.all(np.isfinite(values)) or not 0 <= point.confidence <= 1:
                raise ValueError("Invalid body or hand landmark evidence")


def _face_record(pose, warnings):
    if pose is None or not pose.faces:
        warnings.append("face_geometry_unavailable_skin_face_disabled")
        return None
    if len(pose.faces) != 1:
        warnings.append("multiple_faces_require_target_selection")
        return None
    face = pose.faces[0]
    box = face.get("bbox", {})
    try:
        values = np.array([box[name] for name in ("x", "y", "width", "height")], float)
    except (KeyError, TypeError, ValueError):
        raise ValueError("Face evidence contains an invalid bounding box") from None
    if not np.all(np.isfinite(values)) or min(values[2:]) < 8:
        warnings.append("face_geometry_too_small_or_invalid")
        return None
    if not isinstance(face.get("landmarks"), dict):
        warnings.append("face_features_unavailable_skin_face_disabled")
        return None
    feature_count = 0
    for name in ("leftEye", "rightEye", "outerLips"):
        points = face["landmarks"].get(name, [])
        if len(points) < 3:
            continue
        feature_count += 1
    if feature_count < 3:
        warnings.append("face_features_insufficient_skin_face_disabled")
        return None
    return face


def _rect(size, box):
    image = Image.new("L", size)
    ImageDraw.Draw(image).rectangle(box, fill=255)
    return np.asarray(image, dtype=np.float32) / 255.


def analyze_regions(image, image_path=None, *, max_edge=1024, evidence=None,
                    pose=None, refine_edges=True):
    """Build candidate regions, optional geometry-based skin sampling parts.

    ``evidence`` accepts exact-size normalized probability arrays. It disables
    automatic model calls, including pose, unless explicit ``pose`` is given.
    ``protected_features`` applies to local skin residuals, not base colour.
    Missing dependencies/evidence produce explicit blocked/limited diagnostics.
    """
    if not isinstance(image, Image.Image) or image.mode != "RGB" or min(image.size) < 8:
        raise ValueError("Perception requires a canonical RGB image of at least 8x8")
    if image.width * image.height > 32_000_000:
        raise ValueError("Perception exceeds the 32 megapixel admission limit")
    if type(max_edge) is not int or not 256 <= max_edge <= 1536:
        raise ValueError("max_edge must be an integer in 256..1536")
    if type(refine_edges) is not bool:
        raise ValueError("refine_edges must be a boolean")
    proxy = make_proxy(image, max_edge=max_edge)
    shape, pshape = (image.height, image.width), (proxy.height, proxy.width)
    warnings = []
    identity = {"implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    empty = np.zeros(pshape, np.float32)
    classes = {key: empty.copy() for key in ("face_skin", "body_skin", "garment", "hair", "accessories")}
    full_protected = np.zeros(shape, np.float32)
    path = image_path or "<canonical-memory-image>"
    if evidence is not None:
        if not isinstance(evidence, dict) or set(evidence) - _EVIDENCE_KEYS:
            raise ValueError("Unsupported perception evidence keys")
        if "person" not in evidence:
            raise ValueError("Supplied perception evidence requires person coverage")
        checked = {key: checked_alpha(value, shape, key) for key, value in evidence.items()}
        person = checked["person"]
        if "background" in checked and not np.allclose(checked["background"] + person, 1., atol=1e-6):
            raise ValueError("Person and background evidence must be complementary")
        for key in classes:
            if key in checked:
                classes[key] = _resize(checked[key], proxy.size)
        if "protected_features" in checked:
            full_protected = checked["protected_features"]
        identity["semantic_backend"] = "supplied_evidence_unverified"
        identity["person_backend"] = "supplied_coverage_unverified"
    else:
        person = None
        try:
            person = np.asarray(vision_person_mask(path, canonical_image=image), np.float32) / 255.
            identity["person_backend"] = "apple_vision_accurate"
        except (FileNotFoundError, RuntimeError, OSError, subprocess.SubprocessError):
            warnings.append("person_native_unavailable")
        try:
            parsed = mediapipe_multiclass(proxy)
            for key in classes:
                classes[key] = checked_alpha(getattr(parsed, "clothes" if key == "garment" else key), pshape, key)
            identity["semantic_backend"] = parsed.backend
            identity["model_sha256"] = hashlib.sha256(Path(parsed.model_path).read_bytes()).hexdigest()
            if person is None:
                person = _resize(1 - parsed.background, image.size)
                identity["person_backend"] = "semantic_probability_proposal_only"
                warnings.append("person_coverage_from_semantic_probability_requires_review")
        except (FileNotFoundError, RuntimeError, OSError):
            warnings.append("semantic_parser_unavailable_no_skin_or_garment_authority")
            identity["semantic_backend"] = "unavailable"
        if pose is None:
            try:
                pose = vision_pose_evidence(path, canonical_image=proxy)
            except (FileNotFoundError, RuntimeError, OSError, subprocess.SubprocessError):
                warnings.append("pose_evidence_unavailable")
        if person is None:
            person = np.zeros(shape, np.float32)
            identity["person_backend"] = "unavailable"
    _validate_pose(pose)
    person = checked_alpha(person, shape, "person coverage")
    original_person = person
    if refine_edges and np.any((person > 0) & (person < 1)):
        person, edge_report = refine_person_boundary(np.asarray(image, np.float32) / 255., person,
                                                   radius=max(2, min(16, round(max(image.size) / 500))))
    else:
        edge_report = {"method": "unchanged_coverage", "physical_alpha_verified": False,
                       "known_pixels_changed": 0}
    person_proxy = _resize(person, proxy.size)
    face = _face_record(pose, warnings)
    if face is not None:
        full_protected = np.maximum(full_protected, _face_feature_protection(pose, face, image.size))
    # Any positive authored protection removes authority. Never blur it outward
    # and then interpolate skin back over its protected core.
    full_protected = (full_protected > .005).astype(np.float32)
    protected = _resize(full_protected, proxy.size, nearest=True) > 0
    if face is None:
        classes["face_skin"] = empty.copy()
    authorized = {}
    for name in classes:
        others = [value for key, value in classes.items() if key != name]
        competing = np.maximum.reduce(others)
        # Face and exposed body skin are one family, not conflicting classes.
        if name in {"face_skin", "body_skin"}:
            competing = np.maximum.reduce([classes[k] for k in ("garment", "hair", "accessories")])
        authorized[name] = _authorized(classes[name], competing, person_proxy, protected)
    masks = {"person": person, "background": (1-person).astype(np.float32),
             "protected_features": full_protected}
    for name, support in authorized.items():
        # Authorization is upsampled as a support, not as parser confidence.
        full = _resize(support, image.size)
        full *= (person >= .8)
        if name in {"face_skin", "body_skin"}:
            full[full_protected > 0] = 0
        masks[name] = full.astype(np.float32)
    masks["skin"] = np.maximum(masks["face_skin"], masks["body_skin"])
    masks["unknown_person"] = np.maximum(0, person - np.maximum.reduce(
        [masks[k] for k in ("skin", "hair", "garment", "accessories")])).astype(np.float32)
    # Anatomical parts are sampling support only. They do not partition edits.
    for part in _PARTS:
        masks[part] = np.zeros(shape, np.float32)
    if face is not None:
        box = face["bbox"]
        x, y = float(box["x"]) * image.width / pose.width, float(box["y"]) * image.height / pose.height
        w, h = float(box["width"]) * image.width / pose.width, float(box["height"]) * image.height / pose.height
        windows = {"forehead": (.27, .08, .73, .29), "left_cheek": (.14, .44, .40, .70),
                   "right_cheek": (.60, .44, .86, .70)}
        for name, (l, t, r, b) in windows.items():
            window = _rect(image.size, (x+l*w, y+t*h, x+r*w, y+b*h))
            masks[name] = ((masks["face_skin"] >= .99) & (window > 0)).astype(np.float32)
    ys, xs = np.nonzero(person_proxy >= .5)
    if len(xs) and pose is not None:
        pbox = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
        geometries, _ = _pose_geometry(pose, proxy.size, pbox, face)
        for name in ("neck", "arms", "hands"):
            geometry = _resize(geometries[name], image.size)
            masks[name] = ((masks["body_skin"] >= .99) & (geometry >= .2)).astype(np.float32)
    part_reports = {}
    minimum = max(64, round(image.width * image.height / 100000))
    for name in (*_PARTS, "face_skin", "body_skin", "garment", "hair"):
        core_pixels = int(np.count_nonzero(masks[name] >= .99))
        if name in _PARTS and core_pixels < minimum:
            masks[name][:] = 0
        part_reports[name] = {"status": "measurable_candidate" if core_pixels >= minimum else "unmeasurable",
                              "core_pixels": core_pixels, "review_required": True,
                              "physical_skin_truth_verified": False}
    if not np.any(person >= .5):
        status = "blocked"
        warnings.append("no_reliable_person_coverage")
    elif warnings:
        status = "limited"
    else:
        status = "review"
    return PerceptionResult(masks, {
        "schema": "echo.perception.v2", "accepted": False, "quality_status": status,
        "width": image.width, "height": image.height, "proxy_size": list(proxy.size),
        "confidence_used_as_edit_opacity": False, "protection_scope": "local_skin_residual_only",
        "anatomical_parts_are_sampling_only": True, "parts": part_reports,
        "warnings": sorted(set(warnings)), "edge_refinement": edge_report,
        "person_coverage_changed_pixels": int(np.count_nonzero(person != original_person)),
        "identity": identity,
    })

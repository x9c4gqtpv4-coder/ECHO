import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.perception_v2 import analyze_regions, refine_person_boundary
from batch_color.pose import PoseEvidence, PosePoint


def face_pose(width=100, height=100):
    return PoseEvidence(width, height, ({
        "bbox": {"x": 25, "y": 10, "width": 50, "height": 55},
        "landmarks": {
            "leftEye": [{"x": 33, "y": 31}, {"x": 42, "y": 31}, {"x": 40, "y": 36}],
            "rightEye": [{"x": 58, "y": 31}, {"x": 67, "y": 31}, {"x": 60, "y": 36}],
            "outerLips": [{"x": 42, "y": 48}, {"x": 59, "y": 48}, {"x": 50, "y": 54}],
        },
    },), (), (), "synthetic")


class PerceptionV2Tests(unittest.TestCase):
    def scene(self):
        image = Image.new("RGB", (100, 100), (160, 130, 105))
        person = np.zeros((100, 100), np.float32)
        person[:, 20:80] = 1
        face = np.zeros_like(person)
        face[10:65, 25:75] = .92
        clothes = np.zeros_like(person)
        clothes[65:, 20:80] = .96
        return image, {"person": person, "face_skin": face, "garment": clothes}

    def test_geometry_dtype_and_complement(self):
        image, evidence = self.scene()
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        for mask in result.masks.values():
            self.assertEqual(mask.shape, (100, 100))
            self.assertEqual(mask.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(mask)))
        np.testing.assert_array_equal(result.masks["person"] + result.masks["background"], 1.)
        self.assertFalse(result.diagnostics["accepted"])

    def test_confidence_variation_does_not_become_interior_opacity(self):
        image, evidence = self.scene()
        evidence["face_skin"][15:25, 35:50] = .7
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        mask = result.masks["face_skin"]
        self.assertAlmostEqual(float(mask[20, 40]), float(mask[20, 60]), places=5)
        self.assertGreater(float(mask[20, 40]), .99)

    def test_lips_and_eye_protection_remains_exact_zero(self):
        image, evidence = self.scene()
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        protect = result.masks["protected_features"] > 0
        self.assertGreater(int(protect.sum()), 0)
        self.assertFalse(np.any(result.masks["skin"][protect]))
        self.assertFalse(np.any(result.masks["face_skin"][protect]))

    def test_no_face_evidence_means_no_invented_face_samples(self):
        image, evidence = self.scene()
        result = analyze_regions(image, evidence=evidence, refine_edges=False)
        self.assertFalse(np.any(result.masks["face_skin"]))
        for name in ("forehead", "left_cheek", "right_cheek"):
            self.assertFalse(np.any(result.masks[name]))
        self.assertEqual(result.diagnostics["parts"]["forehead"]["status"], "unmeasurable")

    def test_outline_growth_requires_a_nearby_seed_and_no_competing_label(self):
        from batch_color.perception_v2 import _outline_support
        support = np.zeros((12,12),np.float32)
        support[4:9,4:8] = 1
        person = np.full_like(support,.4)
        probability = np.full_like(person,.6)
        competing = np.zeros_like(support)
        competing[3,5] = .61
        protected = np.zeros_like(person,bool)
        protected[3,6] = True
        expanded = _outline_support(support,probability,competing,person,protected)
        self.assertEqual(expanded[3,4],1)
        self.assertEqual(expanded[3,5],0)
        self.assertEqual(expanded[3,6],0)
        self.assertEqual(expanded[0,0],0)

    def test_evidence_is_not_reinterpreted_as_a_fresh_automatic_mask(self):
        image, evidence = self.scene()
        evidence["person"][:,20] = .45
        with patch("batch_color.perception_v2.refine_person_alpha", side_effect=AssertionError):
            result = analyze_regions(image,evidence=evidence,pose=face_pose(),refine_edges=True)
        np.testing.assert_array_equal(result.masks["person"], evidence["person"])
        self.assertTrue(np.all(result.masks["garment"] <= evidence["person"]))

    def test_competing_clothes_evidence_cannot_be_skin(self):
        image, evidence = self.scene()
        evidence["garment"][10:65, 25:75] = .94
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        self.assertFalse(np.any(result.masks["face_skin"]))
        self.assertFalse(np.any(result.masks["skin"]))

    def test_supplied_protection_cannot_be_regrown(self):
        image, evidence = self.scene()
        protected = np.zeros((100, 100), np.float32)
        protected[10:35, 25:50] = 1
        evidence["protected_features"] = protected
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        self.assertFalse(np.any(result.masks["skin"][protected > 0]))

    def test_evidence_is_not_modified_and_no_person_spill(self):
        image, evidence = self.scene()
        original = {k: v.copy() for k, v in evidence.items()}
        result = analyze_regions(image, evidence=evidence, pose=face_pose(), refine_edges=False)
        for key in evidence:
            np.testing.assert_array_equal(evidence[key], original[key])
        for name in ("skin", "garment", "hair"):
            self.assertFalse(np.any(result.masks[name][evidence["person"] == 0]))

    def test_nan_wrong_shape_and_out_of_range_rejected(self):
        image, evidence = self.scene()
        for bad in (np.ones((99, 100)), np.full((100, 100), np.nan), np.full((100, 100), 1.1)):
            with self.subTest(shape=bad.shape, value=float(bad[0, 0])):
                with self.assertRaises(ValueError):
                    analyze_regions(image, evidence={**evidence, "face_skin": bad}, refine_edges=False)

    def test_multi_person_face_target_is_not_silently_selected(self):
        image, evidence = self.scene()
        pose = face_pose()
        pose = PoseEvidence(100, 100, pose.faces * 2, (), (), "synthetic")
        result = analyze_regions(image, evidence=evidence, pose=pose, refine_edges=False)
        self.assertFalse(np.any(result.masks["face_skin"]))
        self.assertIn("multiple_faces_require_target_selection", result.diagnostics["warnings"])

    def test_unknown_evidence_key_is_rejected(self):
        image, evidence = self.scene()
        with self.assertRaises(ValueError):
            analyze_regions(image, evidence={**evidence, "fac_skin": evidence["face_skin"]}, refine_edges=False)

    def test_missing_lips_never_authorizes_face_correction(self):
        image, evidence = self.scene()
        pose = face_pose()
        del pose.faces[0]["landmarks"]["outerLips"]
        result = analyze_regions(image, evidence=evidence, pose=pose, refine_edges=False)
        self.assertFalse(np.any(result.masks["face_skin"]))
        self.assertIn("face_features_insufficient_skin_face_disabled", result.diagnostics["warnings"])

    def test_all_consumed_geometry_must_be_finite(self):
        image, evidence = self.scene()
        pose = face_pose()
        pose.faces[0]["landmarks"]["leftEyebrow"] = [{"x": np.nan, "y": 22}] * 3
        bad_body = PoseEvidence(100, 100, (), ({"neck": PosePoint(50, np.inf, .9)},), (), "synthetic")
        bad_size = PoseEvidence(0, 100, (), (), (), "synthetic")
        for invalid in (pose, bad_body, bad_size, {"width": 100}):
            with self.subTest(pose=invalid):
                with self.assertRaises(ValueError):
                    analyze_regions(image, evidence=evidence, pose=invalid, refine_edges=False)

    def test_boundary_refinement_is_confined_and_preserves_complement(self):
        rgb = np.full((80, 100, 3), .15, np.float32)
        rgb[:, 50:] = .85
        prior = np.zeros((80, 100), np.float32)
        prior[:, 48:53] = np.linspace(.1, .9, 5)
        prior[:, 53:] = 1
        refined, report = refine_person_boundary(rgb, prior, radius=4)
        np.testing.assert_array_equal(refined[:, :40], prior[:, :40])
        np.testing.assert_array_equal(refined[:, 60:], prior[:, 60:])
        self.assertLess(np.mean(np.abs(refined[:, 50:] - 1)) + np.mean(refined[:, :50]),
                        np.mean(np.abs(prior[:, 50:] - 1)) + np.mean(prior[:, :50]))
        self.assertEqual(report["known_pixels_changed"], 0)
        self.assertFalse(report["physical_alpha_verified"])

    def test_dependency_failure_does_not_invent_semantics(self):
        image, _ = self.scene()
        with patch("batch_color.perception_v2.person_proposal", side_effect=FileNotFoundError("missing")), \
             patch("batch_color.perception_v2.mediapipe_multiclass", side_effect=FileNotFoundError("missing")), \
             patch("batch_color.perception_v2.vision_pose_evidence", side_effect=FileNotFoundError("missing")):
            result = analyze_regions(image)
        self.assertEqual(result.diagnostics["quality_status"], "blocked")
        self.assertFalse(np.any(result.masks["skin"]))
        self.assertFalse(np.any(result.masks["person"]))


if __name__ == "__main__":
    unittest.main()

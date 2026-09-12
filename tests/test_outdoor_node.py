"""ComfyUI outdoor adapter contracts using lightweight, non-mutating tensors."""

import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from batch_color.color import linear_to_srgb
from comfyui_echo import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from comfyui_echo.outdoor_node import ECHOOutdoorMatch, ECHOPairedSurface


class _FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def _mask(box=None, *, width=128, height=96):
    result = np.zeros((height, width), dtype=np.float32)
    if box is None:
        result[:] = 1
    else:
        x0, y0, x1, y1 = box
        result[y0:y1, x0:x1] = 1
    return result


def _image(gain=1.0):
    axis = np.linspace(.06, .28, 128, dtype=np.float32)
    linear = np.repeat(np.tile(axis, (96, 1))[..., None], 3, axis=2) * gain
    return np.rint(np.clip(linear_to_srgb(linear), 0, 1)*255).astype(np.uint8)


def _image_tensor(pixels):
    pixels = np.asarray(pixels)
    if pixels.ndim == 3:
        pixels = pixels[None]
    return _FakeTensor(pixels.astype(np.float32)/255.)


def _pair(source_sample=None, reference_sample=None, *, region="background", name="surface", previous=None):
    return ECHOPairedSurface().pair(
        _FakeTensor(_mask() if source_sample is None else source_sample),
        _FakeTensor(_mask() if reference_sample is None else reference_sample),
        region, name, True, previous,
    )[0]


class OutdoorNodeTests(unittest.TestCase):
    def setUp(self):
        self.source = _image()
        self.reference = _image(1.25)
        self.node = ECHOOutdoorMatch()
        self.fake_torch = SimpleNamespace(from_numpy=lambda value: value)

    def run_node(self, *, source=None, reference=None, source_background=None,
                 reference_background=None, pairs=None, protect=None, strength=1.):
        with patch.dict(sys.modules, {"torch": self.fake_torch}):
            return self.node.match(
                _image_tensor(self.source if source is None else source),
                _image_tensor(self.reference if reference is None else reference),
                _FakeTensor(_mask() if source_background is None else source_background),
                _FakeTensor(_mask() if reference_background is None else reference_background),
                _pair() if pairs is None else pairs,
                strength=strength,
                protect_mask=None if protect is None else _FakeTensor(protect),
            )

    def test_outdoor_nodes_are_discoverable_without_replacing_reference_match(self):
        self.assertIs(NODE_CLASS_MAPPINGS["ECHOOutdoorMatch"], ECHOOutdoorMatch)
        self.assertIs(NODE_CLASS_MAPPINGS["ECHOPairedSurface"], ECHOPairedSurface)
        self.assertIn("ECHOReferenceMatch", NODE_CLASS_MAPPINGS)
        self.assertIn("ECHOOutdoorMatch", NODE_DISPLAY_NAME_MAPPINGS)
        self.assertEqual(ECHOOutdoorMatch.RETURN_TYPES, ("IMAGE", "STRING"))
        default = ECHOPairedSurface.INPUT_TYPES()["required"]["confirm_comparable_surface"][1]["default"]
        self.assertIs(default, False)

    def test_pair_requires_explicit_boolean_confirmation(self):
        builder = ECHOPairedSurface()
        for confirmation in (False, None, 1, "true"):
            with self.subTest(confirmation=confirmation), self.assertRaises(ValueError):
                builder.pair(_FakeTensor(_mask()), _FakeTensor(_mask()), "background", "sky", confirmation)

    def test_pair_chaining_preserves_previous_and_supports_multiple_same_material_samples(self):
        top, bottom = _mask((0, 0, 128, 48)), _mask((0, 48, 128, 96))
        previous = _pair(top, top, name="sky_upper")
        original_source = previous[0]["source"].copy()
        pairs = _pair(bottom, bottom, name="sky_lower", previous=previous)
        self.assertEqual(len(previous), 1)
        self.assertEqual(len(pairs), 2)
        self.assertIsNot(previous, pairs)
        np.testing.assert_array_equal(previous[0]["source"], original_source)
        output, report_json = self.run_node(pairs=pairs)
        self.assertGreater(float(np.max(np.abs(output[0]-self.source/255.))), .01)
        report = json.loads(report_json)[0]
        self.assertEqual(len(report["regions"][0]["anchors"]), 2)
        self.assertEqual(report["status"], "review")
        self.assertFalse(report["accepted"])

    def test_pair_rejects_bad_names_region_and_previous_container(self):
        builder = ECHOPairedSurface()
        for region, name, previous in (
            ("garment", "sample", None), ("person", " ", None),
            ("background", "sample", {}), ("background", "sample", object()),
            ("background", "sample", [None]*32),
        ):
            with self.subTest(region=region, name=name, previous_type=type(previous)), self.assertRaises(ValueError):
                builder.pair(_FakeTensor(_mask()), _FakeTensor(_mask()), region, name, True, previous)

    def test_pair_rejects_wrong_rank_and_nonfinite_tensor_masks(self):
        for bad in (np.zeros((1, 2, 3, 4)), np.full((96, 128), np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                _pair(source_sample=bad)

    def test_render_rejects_forged_surface_objects_and_bad_masks(self):
        valid = _pair()[0]
        bad_items = (
            object(), None, {"region": "background"},
            {**valid, "region": "garment"},
            {**valid, "source": valid["source"].astype(np.float32)},
            {**valid, "source": object()},
            {**valid, "reference": valid["reference"][0]},
            {**valid, "extra": "not_part_of_schema"},
        )
        for bad in bad_items:
            with self.subTest(item_type=type(bad)), self.assertRaises(ValueError):
                self.run_node(pairs=[bad])
        # Appending to a malformed externally provided list must not make its
        # previous item executable as trusted evidence.
        malformed_chain = _pair(previous=[object()])
        with self.assertRaises(ValueError):
            self.run_node(pairs=malformed_chain)

    def test_empty_surface_list_is_not_an_automatic_fallback(self):
        for bad in ([], {}, object()):
            with self.subTest(type=type(bad)), self.assertRaises(ValueError):
                self.run_node(pairs=bad)

    def test_geometry_and_mask_batch_counts_are_never_silently_corrected(self):
        for kwargs in (
            {"source_background": np.ones((48, 64), dtype=np.float32)},
            {"reference_background": np.ones((48, 64), dtype=np.float32)},
            {"protect": np.ones((48, 64), dtype=np.float32)},
            {"pairs": _pair(source_sample=np.ones((48, 64), dtype=np.float32))},
            {"pairs": _pair(reference_sample=np.ones((48, 64), dtype=np.float32))},
            {"source_background": np.ones((3, 96, 128), dtype=np.float32)},
            {"pairs": _pair(source_sample=np.ones((3, 96, 128), dtype=np.float32))},
        ):
            with self.subTest(keys=tuple(kwargs)), self.assertRaises(ValueError):
                self.run_node(**kwargs)

    def test_reference_batch_must_be_one_or_match_source_batch(self):
        sources = np.stack([self.source, self.source, self.source])
        references = np.stack([self.reference, self.reference])
        with self.assertRaises(ValueError):
            self.run_node(source=sources, reference=references)

    def test_one_reference_broadcast_with_per_item_samples_and_edit_masks(self):
        left, right = _mask((0, 0, 64, 96)), _mask((64, 0, 128, 96))
        masks = np.stack([left, right])
        sources = np.stack([self.source, self.source])
        pairs = _pair(source_sample=masks, reference_sample=masks)
        output, report_json = self.run_node(source=sources, source_background=masks, pairs=pairs)
        encoded = np.rint(output*255).astype(np.uint8)
        self.assertEqual(encoded.shape, (2, 96, 128, 3))
        np.testing.assert_array_equal(encoded[0, :, 64:], sources[0, :, 64:])
        np.testing.assert_array_equal(encoded[1, :, :64], sources[1, :, :64])
        self.assertTrue(np.any(encoded[0, :, :64] != sources[0, :, :64]))
        self.assertTrue(np.any(encoded[1, :, 64:] != sources[1, :, 64:]))
        self.assertEqual([r["batch_index"] for r in json.loads(report_json)], [0, 1])

    def test_soft_background_and_person_domains_are_exact_complements(self):
        soft = np.tile(np.linspace(0, 1, 128, dtype=np.float32), (96, 1))
        ref_soft = soft[:, ::-1].copy()
        pairs = _pair(name="background_surface")
        pairs = _pair(region="person", name="person_surface", previous=pairs)
        captured = []

        def capture(source, reference, *, regions, protected_mask, strength):
            captured.append((regions, protected_mask))
            return source.copy(), {"status": "review", "accepted": False}

        with patch("comfyui_echo.outdoor_node.match_outdoor", side_effect=capture):
            self.run_node(source_background=soft, reference_background=ref_soft, pairs=pairs)
        regions, _ = captured[0]
        by_name = {r.name: r for r in regions}
        expected_source = np.rint(soft*255).astype(np.uint8)
        expected_reference = np.rint(ref_soft*255).astype(np.uint8)
        np.testing.assert_array_equal(by_name["background"].source_mask, expected_source)
        np.testing.assert_array_equal(by_name["person"].source_mask, 255-expected_source)
        np.testing.assert_array_equal(by_name["background"].reference_mask, expected_reference)
        np.testing.assert_array_equal(by_name["person"].reference_mask, 255-expected_reference)
        self.assertGreater(len(np.unique(np.asarray(by_name["background"].source_mask))), 100)

    def test_protect_white_preserves_exact_source_codes(self):
        source = self.source.copy()
        source[32:72, 40:88] = (255, 250, 235)
        protect = _mask((40, 32, 88, 72))
        sample = _mask((0, 0, 128, 24))
        output, report_json = self.run_node(
            source=source, protect=protect, pairs=_pair(sample, sample),
        )
        result = np.rint(output[0]*255).astype(np.uint8)
        np.testing.assert_array_equal(result[protect == 1], source[protect == 1])
        self.assertTrue(np.any(result[protect == 0] != source[protect == 0]))
        self.assertEqual(json.loads(report_json)[0]["protected_pixels_changed"], 0)

    def test_builder_and_render_never_mutate_input_tensor_or_previous_masks(self):
        source = _image_tensor(self.source)
        reference = _image_tensor(self.reference)
        background = _FakeTensor(_mask()[None])
        sample = _FakeTensor(_mask((0, 0, 128, 24))[None])
        inputs = (source, reference, background, sample)
        before = [x.value.copy() for x in inputs]
        pairs = ECHOPairedSurface().pair(sample, sample, "background", "sky", True)[0]
        prior = [item["source"].copy() for item in pairs]
        with patch.dict(sys.modules, {"torch": self.fake_torch}):
            self.node.match(source, reference, background, background, pairs)
        for tensor, original in zip(inputs, before):
            np.testing.assert_array_equal(tensor.value, original)
        for item, original in zip(pairs, prior):
            np.testing.assert_array_equal(item["source"], original)


if __name__ == "__main__":
    unittest.main()

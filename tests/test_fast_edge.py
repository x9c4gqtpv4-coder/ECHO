import os
import unittest
from unittest.mock import patch

import numpy as np
from batch_color import edge_detail, fast_render


class EdgeKernelTests(unittest.TestCase):
    def test_fallback_without_an_accelerator(self):
        with patch.dict(os.environ, {'ECHO_RENDER_LIBRARY':'/missing/echo.dylib'}):
            self.assertIsNone(fast_render.edge_kernel())

    def test_compiled_projection_agrees_with_portable_equations(self):
        if fast_render.edge_kernel() is None:
            self.skipTest("Native edge kernel is not built")
        rng = np.random.default_rng(515)
        for radius in (4, 8, 15, 20, 41, 60, 96):
            y, x = np.indices((191,253))
            m = (x - y//8 + 12*np.sin(y*.08))
            prior = np.clip((144-m)*11, 0, 255).astype(np.uint8)
            a = np.clip((140-m)/11, 0, 1)
            a[(x==145+y//12) & (y<165)] = .63
            rgb = np.array([213,221,202]) + a[...,None]*[-128,-191,-132]
            rgb = np.clip(rgb+rng.normal(0,2,rgb.shape),0,255).astype(np.uint8)
            # Exercise non-contiguous inputs, partial grid cells and odd / even steps.
            args = rgb[:, ::-1], prior[:, ::-1], radius
            with patch.dict(os.environ, {'ECHO_RENDER_LIBRARY':'/missing/echo.dylib'}):
                (ref, alpha), slow = edge_detail._refine(*args, as_mask=True, unmix=True)
            (clean, result), stats = edge_detail._refine(*args, as_mask=True, unmix=True)
            self.assertEqual(stats['projection_backend'], 'native')
            self.assertEqual(slow['supported_pixels'],stats['supported_pixels'])
            self.assertGreater(stats['changed_pixels'],0)
            self.assertLessEqual(np.max(np.abs(np.asarray(result,int)-np.asarray(alpha,int))),1)
            self.assertLessEqual(np.max(np.abs(np.asarray(clean,int)-np.asarray(ref,int))),1)
            opaque = np.asarray(result)==255
            np.testing.assert_array_equal(np.asarray(clean)[opaque], args[0][opaque])
            mask, _ = edge_detail.refine_person_mask(*args[:2], radius=radius)
            np.testing.assert_array_equal(mask, result)

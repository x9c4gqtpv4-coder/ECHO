import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch_color.renderer_v2 import FloatRegionPlan, render_base, float_region_stats
from batch_color.sku_pipeline import RegionPlan, apply_region_plans, RegionStats, scene_style_target


class RendererV2Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.rgb = rng.uniform(.15, .8, (40, 48, 3)).astype(np.float32)
        self.mask = np.ones((40, 48), np.float32)
        self.stats = float_region_stats(self.rgb, self.mask)

    def test_identity_preserves_high_precision_pixels(self):
        p = FloatRegionPlan('person', self.mask, self.stats, self.stats, .58, .06, .02)
        output, report = render_base(self.rgb, [p])
        np.testing.assert_array_equal(output, self.rgb)
        self.assertTrue(report['no_op'])

    def test_noop_skips_color_conversion_but_still_validates(self):
        p = FloatRegionPlan('person', self.mask, self.stats, self.stats, .58, .06, .02)
        with patch('batch_color.renderer_v2.srgb_to_oklab', side_effect=AssertionError('unnecessary conversion')):
            result,report = render_base(self.rgb,[p])
            np.testing.assert_array_equal(result,self.rgb)
            self.assertEqual(report['editable_pixels'],0)
            with self.assertRaises(ValueError):
                render_base(self.rgb,[FloatRegionPlan('person',self.mask[:1],self.stats,self.stats,0,.06,.02)])

    def test_float_implementation_tracks_existing_color_formula(self):
        u8 = np.round(self.rgb * 255).astype(np.uint8)
        rgb = u8.astype(np.float32) / 255
        s = self.stats
        target = RegionStats(s.pixels, tuple(v + .025 for v in s.l_quantiles), s.a_median+.008, s.b_median-.01, 0)
        mask = Image.fromarray(np.full(self.mask.shape, 255, np.uint8))
        old, _ = apply_region_plans(Image.fromarray(u8), [RegionPlan('person',mask,s,target,.58,.06,.02)])
        new, _ = render_base(rgb, [FloatRegionPlan('person',self.mask,s,target,.58,.06,.02)])
        np.testing.assert_allclose(np.round(new*255), np.asarray(old), atol=1)

    def test_bounded_scene_targets_track_legacy_even_outside_observed_range(self):
        u8=np.round(self.rgb*255).astype(np.uint8);rgb=u8.astype(np.float32)/255
        cases=[
            ((.1,.2,.4,.6,.8,.95,.99),(.3,.35,.4,.5,.6,.7,.75),(.4,.45,.5,.6,.7,.8,.85)),
            ((.01,.03,.2,.4,.6,.8,.9),(.4,.45,.5,.6,.7,.8,.85),(.3,.35,.4,.5,.6,.7,.75)),
            ((.4,.405,.410,.415,.42,.425,.43),(.1,.2,.3,.4,.5,.6,.7),(.4,.41,.42,.43,.44,.45,.46)),
        ]
        mask=Image.fromarray(np.full(self.mask.shape,255,np.uint8))
        for person_q,bg_q,ref_q in cases:
            s=RegionStats(1000,person_q,0.,0.,0.)
            bg=RegionStats(1000,bg_q,0.,0.,0.);ref=RegionStats(1000,ref_q,0.,0.,0.)
            target=scene_style_target(s,bg,ref,luminance_scale=.6,chroma_scale=.55)
            old,_=apply_region_plans(Image.fromarray(u8),[RegionPlan('person',mask,s,target,.58,.06,.02)])
            new,_=render_base(rgb,[FloatRegionPlan('person',self.mask,s,target,.58,.06,.02)])
            np.testing.assert_allclose(np.round(new*255),np.asarray(old),atol=1)

    def test_observed_stats_remain_strict_and_targets_cannot_exceed_scene_envelope(self):
        for q in ((-.01,.1,.2,.3,.4,.5,.6),(.1,.2,.3,.4,.5,.6,1.01),(.1,.2,.3,.4,.6,.5,.7)):
            bad=RegionStats(1000,q,0.,0.,0.)
            with self.assertRaises(ValueError):
                render_base(self.rgb,[FloatRegionPlan('person',self.mask,bad,self.stats,.58,.06,.02)])
        for q in ((-.061,.1,.2,.3,.4,.5,.6),(.1,.2,.3,.4,.5,.6,1.061)):
            bad=RegionStats(1000,q,0.,0.,0.)
            with self.assertRaises(ValueError):
                render_base(self.rgb,[FloatRegionPlan('person',self.mask,self.stats,bad,.58,.06,.02)])

    def test_protection_and_outside_are_exact(self):
        m = self.mask.copy(); m[:, :12] = 0
        protected = np.zeros_like(m); protected[10:20,20:30] = 1
        s = self.stats
        target = RegionStats(s.pixels, tuple(v+.02 for v in s.l_quantiles),s.a_median+.003,s.b_median+.003,0)
        result, _ = render_base(self.rgb,[FloatRegionPlan('person',m,s,target,.7,.06,.02)],protected_mask=protected)
        fixed=(m==0)|(protected==1)
        np.testing.assert_array_equal(result[fixed], self.rgb[fixed])
        self.assertTrue(np.any(result[~fixed]!=self.rgb[~fixed]))

    def test_validated_dispatch_preserves_protection_and_report_on_both_paths(self):
        s = self.stats
        target = RegionStats(s.pixels,s.l_quantiles,s.a_median+.01,s.b_median,0)
        region = FloatRegionPlan('a',self.mask,s,target,.5,.06,.02)
        protected = np.zeros_like(self.mask)
        protected[:10] = 1
        with patch('batch_color.renderer_v2.try_render_float',return_value=None) as native:
            with self.assertRaises(ValueError):
                render_base(self.rgb,[region,FloatRegionPlan('b',self.mask,s,target,.5,.06,.02)])
            native.assert_not_called()
            expected,details = render_base(self.rgb,[region],protected_mask=protected)
            self.assertIs(native.call_args.args[2],protected)
            native.return_value = (expected, details['gamut_clipped_pixels'], details['editable_pixels'])
            with patch('batch_color.renderer_v2.srgb_to_oklab', side_effect=AssertionError('double render')):
                result,report = render_base(self.rgb,[region],protected_mask=protected)
            self.assertEqual(report,details)
            self.assertEqual(report['protected_changed_pixels'],0)
            np.testing.assert_array_equal(result[:10],self.rgb[:10])

    def test_invalid_input_is_rejected_even_for_noop(self):
        for source in (np.full_like(self.rgb,np.nan),self.rgb*2,self.rgb.astype(np.uint8)):
            with self.assertRaises(ValueError):render_base(source,[])
        with self.assertRaises(ValueError):
            render_base(self.rgb,[FloatRegionPlan('bad',self.mask[:2],self.stats,self.stats,.5,.06,.02)])

    def test_overlapping_roles_and_nonfinite_stats_are_rejected(self):
        p=FloatRegionPlan('a',self.mask,self.stats,self.stats,.5,.06,.02)
        with self.assertRaises(ValueError): render_base(self.rgb,[p,p])
        s=RegionStats(100,(float('nan'),)*7,0,0,0)
        with self.assertRaises(ValueError): render_base(self.rgb,[FloatRegionPlan('a',self.mask,s,s,.5,.06,.02)])

    def test_tile_size_does_not_change_result(self):
        s=self.stats
        target=RegionStats(s.pixels,tuple(v+.02 for v in s.l_quantiles),s.a_median,s.b_median,0)
        plans=[FloatRegionPlan('a',self.mask,s,target,.5,.06,.02)]
        a,_=render_base(self.rgb,plans,tile_rows=7)
        b,_=render_base(self.rgb,plans,tile_rows=32)
        np.testing.assert_array_equal(a,b)

    def test_stats_exclude_uncertain_pixels(self):
        mask=np.ones((20,20),np.float32);mask[:10]=.6
        image=np.full((20,20,3),.5,np.float32);image[:10]=.9
        a=float_region_stats(image,mask)
        b=float_region_stats(np.full_like(image,.5),np.ones_like(mask))
        self.assertEqual(a.l_quantiles,b.l_quantiles)

    def test_stats_stream_indices_and_preserve_deterministic_sampling(self):
        image=np.linspace(.1,.8,400*400*3,dtype=np.float32).reshape(400,400,3)
        mask=np.ones((400,400),np.float32);mask[10:20,10:20]=0
        real=np.flatnonzero
        def bounded(array):
            self.assertLessEqual(array.size,131072)
            return real(array)
        with patch('batch_color.renderer_v2.np.flatnonzero',side_effect=bounded):
            actual=float_region_stats(image,mask,max_samples=1000)
        indices=real(mask.ravel()>=.95)
        indices=indices[np.linspace(0,len(indices)-1,1000,dtype=np.int64)]
        from batch_color.color import srgb_to_oklab
        expected=srgb_to_oklab(image.reshape(-1,3)[indices])
        np.testing.assert_array_equal(actual.l_quantiles,np.quantile(expected[:,0],[.05,.1,.25,.5,.75,.9,.95]))
        for invalid in (0,200001,True,5.5):
            with self.assertRaises(ValueError):float_region_stats(image,mask,max_samples=invalid)


if __name__ == '__main__':unittest.main()

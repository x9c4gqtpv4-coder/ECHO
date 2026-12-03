import unittest
import numpy as np

from batch_color.skin_calibration import fit_skin_residual, apply_skin_residual
from batch_color.skin_calibration import split_sampling_mask
from batch_color.color import srgb_to_oklab


class SkinCalibrationTests(unittest.TestCase):
    def test_no_evidence_does_not_authorize_skin_change(self):
        a=np.full((40,40,3),[.65,.45,.35],np.float32);m=np.ones((40,40),np.float32)
        with self.assertRaises(ValueError):fit_skin_residual(a,a,m,m,target_policy='scene_other_person')

    def test_candidate_is_explicit_bounded_and_not_approved(self):
        s=np.full((40,40,3),[.7,.44,.36],np.float32);r=np.full_like(s,[.68,.46,.36]);m=np.ones((40,40),np.float32)
        p=fit_skin_residual(s,r,m,m,target_policy='same_sku_candidate')
        self.assertFalse(p['accepted']);self.assertFalse(p['same_subject_verified'])
        self.assertLessEqual(np.linalg.norm(p['delta_ab']),.008001)

    def test_noop_and_protected_features_are_exact(self):
        s=np.full((40,40,3),[.65,.45,.35],np.float32);m=np.ones((40,40),np.float32)
        p=fit_skin_residual(s,s,m,m,target_policy='same_sku_candidate')
        out,_=apply_skin_residual(s,m,p)
        np.testing.assert_array_equal(s,out)
        r=np.full_like(s,[.66,.46,.34]);p=fit_skin_residual(s,r,m,m,target_policy='same_sku_candidate')
        protected=np.zeros_like(m);protected[10:20,10:20]=1;m[:5]=0
        out,_=apply_skin_residual(s,m,p,protected_mask=protected)
        fixed=(m==0)|(protected==1)
        np.testing.assert_array_equal(s[fixed],out[fixed])

    def test_uniform_interior_not_confidence_patches(self):
        s=np.full((40,40,3),[.65,.45,.35],np.float32);m=np.ones((40,40),np.float32)
        r=np.full_like(s,[.66,.46,.34]);p=fit_skin_residual(s,r,m,m,target_policy='same_sku_candidate')
        out,_=apply_skin_residual(s,m,p)
        np.testing.assert_array_equal(out[3,3],out[35,35])

    def test_missing_skin_does_not_report_success(self):
        s=np.full((40,40,3),.5,np.float32);m=np.zeros((40,40),np.float32)
        p=fit_skin_residual(s,s,m,m,target_policy='same_sku_candidate')
        self.assertEqual(p['status'],'not_measurable')
        out,report=apply_skin_residual(s,m,p)
        np.testing.assert_array_equal(s,out);self.assertFalse(report['applied'])

    def test_delta_cannot_be_forged_to_exceed_bound(self):
        s=np.full((40,40,3),.5,np.float32);m=np.ones((40,40),np.float32)
        p=fit_skin_residual(s,s,m,m,target_policy='same_sku_candidate');p['delta_ab']=[.1,.1]
        with self.assertRaises(ValueError):apply_skin_residual(s,m,p)

    def test_invalid_mask_values_in_heldout_tiles_are_not_erased(self):
        s=np.full((40,40,3),[.65,.45,.35],np.float32)
        for value in (float('nan'),float('inf'),-.1,1.1):
            m=np.ones((40,40),np.float32)
            m[1,20]=value  # Odd checkerboard tile excluded from the fit.
            with self.assertRaises(ValueError):
                fit_skin_residual(s,s,m,np.ones_like(m),target_policy='same_sku_candidate')
            with self.assertRaises(ValueError):
                fit_skin_residual(s,s,np.ones_like(m),m,target_policy='same_sku_candidate')

    def test_sampling_partition_requires_valid_2d_mask_and_boolean_selector(self):
        for m in (np.ones(40),np.ones((2,3,4)),np.empty((0,0)),np.array(1.)):
            with self.assertRaises(ValueError):split_sampling_mask(m)
        with self.assertRaises(ValueError):split_sampling_mask(np.ones((20,20)),validation='true')
        mask=np.ones((40,40),np.float32)
        even=split_sampling_mask(mask);odd=split_sampling_mask(mask,validation=True)
        np.testing.assert_array_equal(even+odd,mask)
        self.assertFalse(np.any((even>0)&(odd>0)))

    def test_forged_approval_identity_and_lightness_claims_are_rejected(self):
        s=np.full((40,40,3),[.65,.45,.35],np.float32);m=np.ones((40,40),np.float32)
        p=fit_skin_residual(s,s+.01,m,m,target_policy='same_sku_candidate')
        for key,value in (('accepted',True),('same_subject_verified',True),
                ('physical_skin_color_verified',True),('target_status','confirmed_by_caller'),
                ('lightness_policy','replace_lightness'),('status','approved'),('source_fit_samples',0)):
            forged={**p,key:value}
            with self.assertRaises(ValueError):apply_skin_residual(s,m,forged)

    def test_invalid_parameters_raise_valueerror(self):
        s=np.full((40,40,3),.5,np.float32);m=np.ones((40,40),np.float32)
        for bound in (float('nan'),float('inf'),-.01,.1,'0.008',False):
            with self.assertRaises(ValueError):fit_skin_residual(s,s,m,m,max_delta=bound)
        with self.assertRaises(ValueError):fit_skin_residual(s,s,m,m,target_policy=[])
        p=fit_skin_residual(s,s+.01,m,m,target_policy='same_sku_candidate')
        for strength in (float('nan'),float('inf'),-.1,1.1,'0.5',False):
            with self.assertRaises(ValueError):apply_skin_residual(s,m,p,strength=strength)
        for delta in ([float('nan'),0.],{'a':.001},[0.,0.,0.]):
            with self.assertRaises(ValueError):apply_skin_residual(s,m,{**p,'delta_ab':delta})

    def test_lightness_and_face_neck_chroma_are_preserved_continuously(self):
        intensity=np.linspace(.5,1.0,80)[:,None,None]
        s=np.broadcast_to(intensity*np.array([.65,.45,.35]),(80,40,3)).astype(np.float32)
        anchor=np.full((40,40,3),[.66,.46,.34],np.float32)
        mask=np.ones((80,40),np.float32)
        p=fit_skin_residual(np.full_like(anchor,[.65,.45,.35]),anchor,np.ones((40,40)),np.ones((40,40)),target_policy='same_sku_candidate')
        out,report=apply_skin_residual(s,mask,p,tile_rows=13)
        before,after=srgb_to_oklab(s),srgb_to_oklab(out)
        np.testing.assert_allclose(after[...,0],before[...,0],atol=3e-7)
        changes=after[...,1:]-before[...,1:]
        expected=np.broadcast_to(np.asarray(p['delta_ab'])*.65,changes.shape)
        np.testing.assert_allclose(changes,expected,atol=3e-7)
        self.assertFalse(report['accepted'])
        self.assertEqual(report['target_status'],'unconfirmed_candidate')
        self.assertFalse(report['physical_skin_color_verified'])

    def test_late_tile_gamut_failure_withdraws_all_prior_changes(self):
        s=np.full((80,40,3),[.65,.45,.35],np.float32);m=np.ones((80,40),np.float32)
        anchor=np.full_like(s,[.7,.43,.31])
        p=fit_skin_residual(s,anchor,m,m,target_policy='same_sku_candidate')
        s[-1,-1]=1.
        out,report=apply_skin_residual(s,m,p,tile_rows=10)
        np.testing.assert_array_equal(out,s)
        self.assertFalse(report['applied'])
        self.assertEqual(report['reason'],'gamut_risk_withdrew_entire_residual')
        protection=np.zeros_like(m);protection[-1,-1]=1
        out,report=apply_skin_residual(s,m,p,protected_mask=protection,tile_rows=10)
        self.assertTrue(report['applied'])
        np.testing.assert_array_equal(out[-1,-1],s[-1,-1])


if __name__=='__main__':unittest.main()

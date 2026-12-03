"""The unconfirmed skin candidate must not conceal measured local regression."""
import copy
import unittest
from unittest.mock import patch
import numpy as np

from batch_color.precision_pipeline import PARTS, _residual_gate, _proxy, _skin_trial
from batch_color.skin_calibration import fit_skin_residual


class PrecisionResidualGateTests(unittest.TestCase):
    @staticmethod
    def measurements():
        return {name:{'status':'measured','delta_e00_median':2.,'delta_e00_p90':3.}
                for name in PARTS}

    def test_aggregate_improvement_cannot_hide_any_part_worsening(self):
        before=self.measurements()
        for name in PARTS:
            for metric in ('delta_e00_median','delta_e00_p90'):
                with self.subTest(part=name,metric=metric):
                    after=copy.deepcopy(before)
                    if name!='face_skin':
                        after['face_skin'].update(delta_e00_median=1.,delta_e00_p90=2.)
                    after[name][metric]+=1.
                    label='face' if name=='face_skin' else name
                    self.assertEqual(_residual_gate(before,after),label+'_holdout_worsened')

    def test_measured_part_becoming_unmeasurable_is_not_silent_success(self):
        before=self.measurements()
        for name in PARTS:
            after=copy.deepcopy(before);after[name]['status']='not_measurable'
            self.assertIsNotNone(_residual_gate(before,after),name)

    def test_nonfinite_or_malformed_measurements_cannot_pass(self):
        before=self.measurements()
        for name in PARTS:
            for value in (float('nan'),float('inf'),None,-1.,'2',True):
                for side in ('before','after'):
                    left,right=copy.deepcopy(before),copy.deepcopy(before)
                    (left if side=='before' else right)[name]['delta_e00_median']=value
                    self.assertIsNotNone(_residual_gate(left,right),(name,value,side))

    def test_gate_uses_documented_engineering_tolerances(self):
        before=self.measurements();after=copy.deepcopy(before)
        for name in PARTS:
            after[name]['delta_e00_median']+=.049 if name=='face_skin' else .199
            after[name]['delta_e00_p90']+=.099 if name=='face_skin' else .299
        self.assertIsNone(_residual_gate(before,after))
        for name in PARTS:
            modified=copy.deepcopy(before)
            modified[name]['delta_e00_median']+=.051 if name=='face_skin' else .201
            label='face' if name=='face_skin' else name
            self.assertEqual(_residual_gate(before,modified),label+'_holdout_worsened')

    def test_missing_nonface_evidence_is_explicitly_not_a_proof(self):
        before=self.measurements();after=copy.deepcopy(before)
        for name in ('neck','hands','arms'):
            before[name]={'status':'not_measurable'};after[name]={'status':'not_measurable'}
        self.assertIsNone(_residual_gate(before,after))
        before['face_skin']={'status':'not_measurable'}
        self.assertIsNotNone(_residual_gate(before,after))

    def test_analysis_resize_never_invents_extreme_channel_values(self):
        rgb=np.full((256,256,3),.12,np.float32)
        rgb[:,128:]=.88
        result=_proxy(rgb,80)
        self.assertGreaterEqual(float(result.min()),float(rgb.min()))
        self.assertLessEqual(float(result.max()),float(rgb.max()))
        np.testing.assert_allclose(result.mean(),.5,atol=1e-6)

    def test_strength_selection_never_reads_heldout_measurements(self):
        from batch_color.precision_pipeline import _measure_parts
        source=np.full((128,128,3),[.65,.43,.32],np.float32)
        anchor=np.full_like(source,[.66,.43,.32])
        masks={name:np.ones((128,128),np.float32) for name in (*PARTS,'skin')}
        masks['protected_features']=np.zeros((128,128),np.float32)
        plan=fit_skin_residual(source,anchor,masks['face_skin'],masks['face_skin'],target_policy='same_sku_candidate')
        def only_fit(*args,**kwargs):
            self.assertIs(kwargs['validation'],False)
            return _measure_parts(*args,**kwargs)
        with patch('batch_color.precision_pipeline._measure_parts',side_effect=only_fit):
            result,report=_skin_trial(source,anchor,masks,masks,plan)
        self.assertTrue(report['applied'])
        self.assertEqual(report['strength_selection']['partition'],'even_fit_only')
        self.assertGreater(float(np.abs(result-source).max()),0)

    def test_no_candidate_is_kept_when_all_fit_strengths_regress(self):
        source=np.full((128,128,3),[.65,.43,.32],np.float32)
        anchor=np.full_like(source,[.66,.43,.32])
        masks={name:np.ones((128,128),np.float32) for name in (*PARTS,'skin')}
        masks['protected_features']=np.zeros((128,128),np.float32)
        plan=fit_skin_residual(source,anchor,masks['face_skin'],masks['face_skin'],target_policy='same_sku_candidate')
        with patch('batch_color.precision_pipeline._residual_gate',return_value='neck_holdout_worsened'):
            result,report=_skin_trial(source,anchor,masks,masks,plan)
        np.testing.assert_array_equal(result,source)
        self.assertFalse(report['applied'])
        self.assertEqual(report['strength'],0)
        self.assertEqual(len(report['strength_selection']['attempts']),4)


if __name__=='__main__':unittest.main()

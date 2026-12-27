import unittest

import numpy as np
from PIL import Image

from batch_color.set_guard import exposure_cap, probe_subject, plan_strengths
from batch_color.sku_pipeline import RegionStats


def stats(lightness, a=.01):
    return RegionStats(2000, tuple(lightness + x*.05 for x in range(-3, 4)), a, .01, 0.)


def sample(rgb, skin=True):
    a = np.zeros((160, 96, 3), np.uint8)
    a[:, 19:78] = rgb
    if skin:
        a[6:46, 35:60] = [180, 112, 86]
    return probe_subject(Image.fromarray(a), Image.fromarray((a.max(2)>0).astype('uint8')*255))


class SetGuardTests(unittest.TestCase):
    def test_background_exposure_keeps_requested_bound_and_correct_direction(self):
        self.assertEqual(exposure_cap(stats(.5), stats(.5), .78), .10)
        self.assertEqual(exposure_cap(stats(.5), stats(.8), 0), 0)
        self.assertLessEqual(exposure_cap(stats(.83),stats(.85),.78),.02/.78+1e-6)
        for d in (-.1, .1):
            value = exposure_cap(stats(.5),stats(.5+d),.78)
            self.assertTrue(0 < value <= .10)

    def test_weak_mask_does_not_invent_samples(self):
        sample = probe_subject(Image.new('RGB',(64,80)),Image.new('L',(64,80),110))
        self.assertIsNone(sample.fabric)
        self.assertIsNone(sample.skin)

    def test_only_bound_strength_of_same_person_transform(self):
        same = sample([125,24,55])
        self.assertIsNotNone(same.skin)
        self.assertIsNotNone(same.fabric)
        strengths, audit = plan_strengths([stats(.5), stats(.6)], [same, same], stats(.55), .58)
        self.assertTrue(audit['comparable_proxy'])
        self.assertTrue(all(0<=v<=.58 for v in strengths))
        self.assertLess(max(strengths),.58)
        self.assertLess(audit['chosen_spread'], audit['base_spread'])
        self.assertFalse(audit['physical_color_verified'])

    def test_preserve_original_on_noop_or_missing_confidence(self):
        a,b = sample([20,70,190],False),sample([190,20,70],False)
        strength, audit = plan_strengths([stats(.5),stats(.6)], [a,b],stats(.55), .58)
        self.assertFalse(audit['comparable_proxy'])
        self.assertEqual(strength,[.58,.58])
        same = sample([200,200,190])
        self.assertEqual(plan_strengths([stats(.5)]*3,[same]*3,stats(.5),.58)[0],[.58]*3)
        self.assertEqual(plan_strengths([stats(.5)]*2,[same]*2,stats(.7),0)[0],[0,0])

    def test_warm_region_only_vetoes_large_shift_never_becomes_target(self):
        a = sample([210,140,111])
        self.assertIsNone(a.fabric)
        self.assertIsNotNone(a.skin)
        value, audit=plan_strengths([stats(.4)], [a], stats(.57,.08),.58)
        self.assertLess(value[0],.58)
        self.assertFalse(audit['comparable_proxy'])
        self.assertTrue(audit['skin_limited'][0])

    def test_safe_illumination_change_is_not_a_skin_hue_regression(self):
        warm = sample([215,165,130])
        strength,audit = plan_strengths([stats(.72)], [warm], stats(.62), .58)
        self.assertEqual(strength, [.58])
        self.assertEqual(audit['skin_limited'], [False])

    def test_no_unjustified_change_on_converging_tones(self):
        a,b = sample([90,20,50],False),sample([115,30,56],False)
        strengths, audit=plan_strengths([stats(.48),stats(.51)], [a,b],stats(.495), .58)
        self.assertEqual(strengths, [.58,.58])
        self.assertLessEqual(audit['chosen_spread'],audit['base_spread'])

    def test_background_and_border_do_not_influence_cloth_probe(self):
        rgb = np.full((100,100,3),211,np.uint8)
        m = np.zeros((100,100),np.uint8);m[:,20:80]=255
        rgb[m>0] = [97,28,55]
        a=probe_subject(Image.fromarray(rgb),Image.fromarray(m))
        rgb[m==0]=0
        b=probe_subject(Image.fromarray(rgb),Image.fromarray(m))
        np.testing.assert_allclose(a.fabric, b.fabric)
        self.assertIsNone(a.skin)

    def test_bad_plans_are_refused(self):
        with self.assertRaises(ValueError):
            plan_strengths([stats(.55)],[],stats(.5),.58)
        with self.assertRaises(ValueError):
            plan_strengths([stats(.55)],[sample([170,120,50])],stats(.5),float('nan'))

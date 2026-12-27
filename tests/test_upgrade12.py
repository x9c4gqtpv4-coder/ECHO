import io
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

from PIL import Image, ImageDraw
from batch_color.cli import main
from batch_color import fast_batch
from batch_color.safety import file_hash


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.src = self.root/'A'
        self.src.mkdir()
        self.out = self.root/'out'
        self.args = ['sku-pilot','--dataset-root',str(self.root),'--sku','A',
                     '--output-root',str(self.out),'--run-name','trial']
        self.mask = Image.new('L',(168,208))
        ImageDraw.Draw(self.mask).rectangle((40,0,125,207),fill=255)
        self.photos = []
        for i in range(3):
            p = self.src/('指定场景.png' if not i else f'成品动作{i}.png')
            im = Image.new('RGB',self.mask.size,(194-12*i,207-12*i,200-12*i))
            im.paste((95+3*i, 24, 49),mask=self.mask)
            ImageDraw.Draw(im).rectangle((68,12,95,55),fill=(174,96,63))
            im.save(p)
            self.photos.append(p)
        self.folder = self.root/'manual'
        (self.folder/'蒙版').mkdir(parents=True)
        Image.new('RGB',self.mask.size,(108, 29, 52)).save(self.folder/'标准.png')
        m = Image.new('L',self.mask.size)
        ImageDraw.Draw(m).rectangle((43,65,120,180),fill=255)
        for name in ('标准.png','成品动作1.png','成品动作2.png'):
            m.save(self.folder/'蒙版'/name)

    def test_reject_duplicate_before_legacy_start(self):
        Image.new('RGB',(5,5)).save(self.src/'成品动作1.jpg')
        with patch('batch_color.cli.run_sku_simple_pilot',side_effect=AssertionError):
            self.assertEqual(main(self.args),2)
        self.assertFalse(self.out.exists())

    def test_fast_uses_guard_and_prints_edge_warnings(self):
        def fake(image,path,diagnostics):
            diagnostics.update(review_reasons=['suspected_missing_clothing'])
            return self.mask,'auto'
        user = io.StringIO()
        with patch.object(fast_batch,'person_proposal',side_effect=fake),redirect_stdout(user):
            self.assertEqual(main(self.args+['--fast']),0)
        report = json.loads((self.out/'A/summary.json').read_text())
        self.assertIn('需要复核边缘',user.getvalue())
        self.assertIn('subject_guard',report)
        self.assertNotIn('garment_calibration',report)
        self.assertFalse(report['accepted'])
        for r in report['images'].values():
            self.assertIn('background_exposure',r)
            self.assertLessEqual(r['person_strength_applied'],.58)

    def test_match_opt_in_and_cannot_circumvent_background_only(self):
        for kw in (dict(shared=True,person_strength=0),dict(shared=False),
                   dict(shared=True,garment_check=self.folder)):
            with self.assertRaises(ValueError):
                fast_batch.run_fast_batch(self.photos[1:],self.photos[0],self.out,
                                          garment_match=self.folder,**kw)
            self.assertFalse(self.out.exists())

    def test_explicit_match_is_audited_and_skin_not_retouched(self):
        with patch.object(fast_batch,'person_proposal',return_value=(self.mask,'controlled')):
            self.assertEqual(main(self.args+['--fast','--garment-match',str(self.folder)]),0)
            b,_=fast_batch.run_fast_batch(self.photos[1:],self.photos[0],self.root/'base',shared=True)
        d=self.out/'A'
        report=json.loads((d/'summary.json').read_text())
        self.assertFalse(report['garment_color_verified'])
        self.assertEqual(report['garment_evidence']['standard_sha256'],file_hash(self.folder/'标准.png'))
        self.assertEqual(report['garment_calibration']['applied'],2)
        for f in self.photos[1:]:
            r=report['images'][f.name]
            self.assertLess(r['garment_check']['after']['delta_e00_median'],
                            r['garment_check']['before']['delta_e00_median'])
            with Image.open(d/'待复核候选'/f.name) as new, Image.open(b/'待复核候选'/f.name) as old:
                self.assertEqual(new.crop((0,0,168,60)).tobytes(),old.crop((0,0,168,60)).tobytes())
                self.assertNotEqual(new.getpixel((70,99)),old.getpixel((70,99)))

    def test_report_highlights_regression_and_withdrawal(self):
        row = dict(render=dict(garment_calibration=dict(status='withheld'),
                               newly_clipped_percent_of_editable=2),
                   garment_check=dict(before=dict(status='measured',delta_e00_median=1.),
                                      after=dict(status='measured',delta_e00_median=2.)),
                   background_exposure=dict(before=.73,after=.61,reference=.8),
                   background_before=1,background_after=2)
        data = dict(images={'action':row},count=1,person_before={'max':2},person_after={'max':4})
        fast_batch._report_color(data,True)
        self.assertEqual(len(data['color_review']['action']),4)
        self.assertIn('整套',data['color_review'])
        self.assertEqual(data['garment_calibration']['applied'],0)

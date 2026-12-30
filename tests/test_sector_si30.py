import gzip
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

import numpy as np

from scripts import review_faces_si30 as check

m = check.m
f = check.worker
r = check.ref


class Sectors(unittest.TestCase):
    def test_sampling(self):
        for h in (24,32,48):
            for z in (-.125,.125):
                self.assertAlmostEqual(f.eps(1.25,z,h),7.092)
                self.assertAlmostEqual(f.eps(1.,z,h),4.5828)
                low = f.eps(1.25,z*(1+4/h),h)
                high = f.eps(1.25,z*(1-4/h),h)
                self.assertAlmostEqual(low,f.LO)
                self.assertAlmostEqual(high,f.HI)

    def test_missing_signed(self):
        y = np.array([[1.,1.],[np.nan,np.nan],[1.,-1.]])
        self.assertEqual(r.matches(y,y),[2,1])
        self.assertEqual(r.matches(y[:1],y*1.06),[0,1])

    def test_clock(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pilot = root/'pilot'
            pilot.mkdir()
            (pilot/'ok.json').write_bytes(b'{}')
            a = np.ones((1603,11))
            a[:,0] = np.arange(1603)/8
            p = root/'24-13-dt'
            p.mkdir()
            np.save(p/'samples.npy',a)
            rec = dict(cpu=[1],run=m.sha(m.__file__),sector=m.sha(m.PLAN),library=m.src.m.LIBRARY,
                samples=m.sha(p/'samples.npy'),test=m.sha(pilot/'ok.json'),integrated=True,
                mesh=24,order=13,case='dt',step=138336)
            f = p/'done.json'
            f.write_text(json.dumps(rec))
            np.testing.assert_array_equal(r.read(root,24,13,'dt')[0],a)
            f.write_text(json.dumps(dict(rec,step=69168)))
            with self.assertRaises(ValueError):
                r.read(root,24,13,'dt')

    def test_receipts(self):
        def read(name):
            return json.loads(gzip.decompress(m.PLAN.with_name(name+'-si30.json.gz').read_bytes()))
        a,b = read('sector'),read('faces')
        self.assertEqual(a['code'],m.sha(r.__file__))
        self.assertEqual(b['code'],m.sha(check.__file__))
        self.assertEqual(a['cartesian']['13'],[0,0])
        self.assertEqual(b['eligible'],[13])
        self.assertTrue(b['support'])
        self.assertEqual(b['cartesian']['32-13-base'],[108,0])
        for k in ('32','48'):
            for j in ('12','13','14'):
                self.assertEqual(b['pairs'][f'{k}-{j}-cut'],[18,18])
        self.assertLess(b['stages']['24-14-base']['k'][0],0)

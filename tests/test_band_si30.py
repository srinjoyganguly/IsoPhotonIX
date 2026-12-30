"""The analytic and interface controls use synthetic input in CI."""
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import band_si30 as m


class Passband(unittest.TestCase):
    def test_constant_absorption(self):
        w = np.array([800,805,810,815,820])
        k = np.repeat([w*1e-5],2,axis=0)
        for d in (14.3,110):
            arms = {a:m.limits(w,k,810,d,.006,a) for a in 'ABC'}
            lo,hi,mask,f,g = arms['A']
            self.assertLess(lo,.0081)
            self.assertGreater(hi,.0081)
            self.assertAlmostEqual(hi-lo,2*m.PAD,14)
            self.assertEqual(mask,'X-')
            self.assertGreater(f,g)
            self.assertGreater(g,0)
            self.assertLess(max(m.check(w,k,810,d,arms)),1e-11)
            # A unit-transmission contaminant giving exactly the central value.
            for r in (.30,.35,.37):
                depth = 4000*np.pi*d/810
                start,end = m.power(np.exp(-depth*np.array([.0081,.006])),r)
                self.assertLessEqual(f,(end-start)/(1-start))

    def test_inverse_failure(self):
        r = .35
        self.assertLess(m.inverse(.6,r),0)
        with self.assertRaises(ValueError):
            m.inverse(1.2,r)

    def test_archive(self):
        s = json.loads(gzip.decompress(m.PLAN.with_name('band-si30.json.gz').read_bytes()))
        self.assertEqual(s['script'],m.sha256(Path(m.__file__).read_bytes()).hexdigest())
        self.assertEqual(s['protocol'],m.sha256(m.PLAN.read_bytes()).hexdigest())
        self.assertEqual(s['cases'],[list(v) for v in m.CASES])
        self.assertLess(max(s['errors']),1e-11)
        rows = s['rows']
        self.assertEqual(sum(len(r) for r in rows.values()),120)
        self.assertEqual([(key,i,v['negative']) for key,row in rows.items()
            for i,v in enumerate(row) if v['negative']],[('J-10-limit',8,['C'])])
        self.assertEqual(rows['J-5-centre'][6]['mask'],'X-X-X-')
        self.assertEqual(rows['J-5-round'][6]['mask'],'X-X-G-')
        self.assertEqual(rows['J-10-centre'][6]['mask'],'C+C+C+')
        self.assertTrue(all(x['mask']=='R+C+C+' for x in rows['S-5-centre']))

    def test_central_enclosure(self):
        from scripts import centred_si30 as c
        w = np.arange(800,821,5)
        k = np.array([[.003,.004,.004,.005,.009],[.004,.005,.006,.006,.009]])
        loose = m.limits(w,k,810,14.3,.006,'A')
        coarse = c.bound(w,k,14.3,'A',128)
        lo,hi = c.bound(w,k,14.3,'A',256)
        self.assertTrue(loose[0]<coarse[0]<=lo<hi<=coarse[1]<loose[1])
        for pair in c.samples(w,k,14.3):
            self.assertTrue(lo<=min(pair)<=max(pair)<=hi)
        with self.assertRaises(ValueError):
            c.bound(w,k,14.3,'A',127)
        d = json.loads(gzip.decompress(c.PLAN.with_name('centred-si30.json.gz').read_bytes()))
        self.assertEqual(d['code'],m.sha256(Path(c.__file__).read_bytes()).hexdigest())
        self.assertEqual(d['plan'],m.sha256(c.PLAN.read_bytes()).hexdigest())
        self.assertEqual(len(d['rows']),27)
        self.assertEqual([r[-1] for r in d['rows'][:3]],['X-','X-','G-'])

"""Known-limit checks and independent comparisons from archived signed powers."""
import gzip
import json
import unittest
from pathlib import Path

import numpy as np
from scripts import check_bend30_flux as study


class MutualFlux(unittest.TestCase):
    def test_reverse_wave_rejected_by_signed_pair(self):
        # A negative-x pure wave and its counterpropagating copy carry
        # opposite H. Single-field fits mix both. The paired flux cancels it.
        e = np.array([[1+2j,1j,-1j],[-.3j,.4,1j]])
        v = np.stack([e,-2*e])
        f = np.array([.5j, .6-.3j, -.8])
        b = np.array([.7, -.4, .2j])
        u = f*v+b*v*np.array([1,-1])[:,None,None]
        np.testing.assert_allclose(study.project(u,v),[f,f+b,f-b],atol=1e-14)
        np.testing.assert_allclose(study.flux(u)/study.flux(v),abs(f)**2-abs(b)**2,atol=1e-14)
        np.testing.assert_allclose(study.project(3j*u,3j*v),[f,f+b,f-b],atol=1e-14)
        for bad in (v[:,:1],0*v,v*np.array([1,-1])[:,None,None],np.nan*v):
            with self.assertRaises(ValueError):
                study.project(u,bad)

    def test_preserve_all_raw_failures(self):
        data = json.loads(gzip.decompress(study.OUTPUT.read_bytes()))
        self.assertEqual(data["parents"],list(study.PINS))
        self.assertEqual(data["code"],study.c.sha(Path(study.__file__)))
        for pair,n in (("r28_minus_r24",4),("padded_half_minus_zero_r24",0)):
            row = data[pair]
            self.assertEqual([row[k] for k in ("mpb_power_pass","mpb_phase_pass","mpb_complex_pass")],[n,0,0])
            for route in ("incident","transmitted"):
                trial = row[route]
                self.assertEqual(trial["power_pass"][0],n)
                self.assertEqual(trial["phase_pass"],[0]*3)
                self.assertEqual(trial["complex_pass"],[0]*3)
                for key in ("power","rad"):
                    diff = np.subtract(trial["mutual_"+key],row["mpb_"+key])
                    if key=="rad":
                        diff = (diff+np.pi)%(2*np.pi)-np.pi
                    self.assertAlmostEqual(abs(diff).max(),trial["max_error_"+key][0],places=12)

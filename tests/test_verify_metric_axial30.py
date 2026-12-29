import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from scripts.verify_metric_axial30 import (guide, area, compare, masked, compare_return,
                                          reflection, return_time, read_stage, sha)


class DirectGuide(unittest.TestCase):
    def test_signed_reverse(self):
        a=area(np.array([0.,.2,1]),np.array([0.,.4,1]),True)
        e,h=np.eye(3)[1:, :, None, None]
        phase=np.exp(.7j)
        for sign,expected in ((1,0),(-1,2j)):
            f=2j*phase*np.vstack([e,sign*h])
            self.assertAlmostEqual(guide(f,(e,h),a,.5,phase),expected)

    def test_wrap_and_missing(self):
        def values(t):
            return ([np.exp(1j*np.array([t]))]*2,)
        row=compare(values(3),values(-3),np.array([.2]),None,None)["direct"]
        self.assertAlmostEqual(row["forecast_residual_rad"][0],2*np.pi-6.2)
        with self.assertRaises(AssertionError):
            masked(np.array([0.]),np.array([False]),[0.])

    def test_reciprocal_return_and_phase_origin(self):
        weights = np.array([[.1,.4],[.3,.2]])
        wave = np.array([1.,0,0,0,-1,0])[:,None,None]
        mirrored = wave.copy()
        mirrored[4] *= -1
        phase = np.exp(.7j)
        incident = phase*wave
        reflected = (.13+.09j)*phase*mirrored
        for field,expected in ((incident,0), (2*incident,0), (incident+reflected,.13+.09j)):
            self.assertAlmostEqual(reflection(field,incident,weights,.5,phase),expected)

    def test_return_time_and_eligibility(self):
        a = np.array([.02,.01999,.01,.02,.03])
        gate = return_time(np.tile(a,(3,1)), np.array([.002,0,0,.00201,0]))
        self.assertEqual(gate["amplitude_qualified"].tolist(),[True,True,True,False,True])
        trial = np.tile([.004,.008,.02],(3,1)).astype(complex)
        trial[-1] = [.004,.008*np.exp(.06j),.0211]
        self.assertFalse(return_time(trial,np.zeros(3))["phase_qualified"].any())
        b = a.copy()
        b[-1] += .006
        def value(x):
            return None,None,np.ones(5,bool),(x,gate),None
        q = dict(temporal_aperture_power_qualified=[True]*5)
        flags = dict(amplitude_available=[True,True,True,False,True],
                     amplitude_pass=[True,True,True,False,False],
                     phase_available=[True,False,False,False,True],
                     phase_pass=[True,False,False,False,True],phase_delta_rad=[0,None,None,None,0])
        records = q,q,dict(direct=dict(complex_return_delta_magnitude=abs(b-a),weak_return=flags))
        result = compare_return(value(a),value(b),records)
        self.assertEqual(result["phase_delta_rad"],flags["phase_delta_rad"])
        flags["amplitude_pass"][-1] = True
        with self.assertRaises(AssertionError):
            compare_return(value(a),value(b),records)

    def test_binding_checks_receipt_and_raw(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"device.json"
            raw = path.with_suffix(".npz")
            raw.write_bytes(b"detector")
            path.write_text(json.dumps(dict(raw_sha256=sha(raw))))
            pin = dict(raw_sha256=sha(raw),receipt_sha256=sha(path))
            read_stage(path,pin)
            for k in pin:
                with self.assertRaises(ValueError):
                    read_stage(path,{**pin,k:"wrong"})
            raw.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                read_stage(path,pin)

"""Phase sign, excess lead and gate tests independent of the private GPU fields."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import numpy as np


class Arc(unittest.TestCase):
    def test_pins(self):
        from scripts import measure_arc01 as run
        self.assertEqual(run.sha(run.FORECAST),run.HASH)
        d=json.loads(run.FORECAST.read_bytes())
        for k,name in (("plan","docs/verification/arc01.md"),("code","scripts/forecast_arc01.py")):
            self.assertEqual(d[k],hashlib.sha256((run.ROOT/Path(name)).read_bytes()).hexdigest())
        for r in (24,28):
            row=d["meshes"][str(r)]
            for i,model in enumerate(row["phase_rad"]):
                self.assertEqual([len(model[k]) for k in ("axial","linear","quadratic","cubic")],[1,2,4,8])
                np.testing.assert_allclose(model["axial"][0],
                    row["k"]*(np.pi*3.1+1/r)*np.array(row["axial"][i]),rtol=1e-14)

    @unittest.skipUnless(find_spec("scipy"),"requires SciPy for pulse analysis")
    def test_signed_turn_and_disqualifications(self):
        from scripts import review_arc01 as fit
        k=4.05
        r=24
        L=7.75
        axial=-.019
        bend=-.016
        ph=k*(np.pi*3.1*bend+axial/r)
        prediction=dict(k=k,phase_rad=[dict(arc=[[ph,ph]],flat=[[ph-.05,ph+.05]])],
                        axial=[[axial,axial]],scale_nm=[340,341])
        past=np.exp(1j*np.full((3,10),-3.1))
        current=past*np.exp(1j*np.array([k*L*axial,k*L*axial+ph,k*L*axial+ph]))[:,None]
        original=past,np.ones(10,dtype=bool),L,{}
        v=np.ones(10,dtype=bool)
        def score():
            return fit.compare((current,v,L,{}),original,r,0,prediction,340*bend)
        out=score()
        np.testing.assert_allclose(out["bend_delta"],bend,atol=1e-14)
        self.assertEqual(out["loaded"]["passed"],36)
        self.assertEqual(out["rules"]["arc"]["index"]["passed"],36)
        self.assertEqual(out["rules"]["flat"]["index"]["passed"],0)
        self.assertEqual(out["rules"]["flat"]["phase"]["passed"],36)
        v[0]=False
        self.assertEqual(score()["loaded"]["passed"],32)
        current[0,1]*=np.exp(.04j)
        self.assertEqual(score()["loaded"]["eligible"],28)
        current[2,2]*=np.exp(3j)
        self.assertFalse(score()["unwrap"][2])
        self.assertEqual(score()["loaded"]["full_record_passed"],4)

    @unittest.skipUnless(find_spec("scipy"),"requires SciPy for pulse analysis")
    def test_packet(self):
        from scripts import review_arc01 as fit
        k=2*np.pi/1.548387
        t=np.arange(.1,125,.1)
        y=np.zeros((len(t),2,5,2))
        for i,c in enumerate((25,104)):
            y[:,i,:,i]=(np.exp(-((t-c)/4)**2)*np.cos(k*(t-c)))[:,None]
        z,d=fit.transmission(t,y,k,False,(17,0))
        self.assertTrue(d["usable"])
        self.assertAlmostEqual(abs(z-np.exp(79j*k)),0.,places=6)
        y[:,1]*=1.02
        self.assertFalse(fit.transmission(t,y,k,False,(17,0))[1]["usable"])
        with self.assertRaises(ValueError):
            fit.transmission(t,y,k,False,(24,0))

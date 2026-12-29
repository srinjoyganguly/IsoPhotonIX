import gzip
import json
import unittest

import numpy as np

from scripts import check_weak_transfer as w


class Transfer(unittest.TestCase):
    def test_signed(self):
        d=json.loads(gzip.decompress((w.DOC/"vector-eme-weak-transfer.json.gz").read_bytes()))
        self.assertEqual(d["script"],w.digest(w.Path(w.__file__)))
        self.assertEqual(d["protocol"],w.digest(w.P))
        self.assertEqual(d["stable"],max(d["mesh"])<=.02)
        a,b=np.array(d["S125_re_im"])
        rows=json.loads((w.DOC/"vector-eme-third-meep-step-r32.json").read_bytes())["third_channel"]
        for i,v in enumerate(rows):
            s=a+1j*b
            t,r=s[1-i,i],s[i,i]
            u,z=complex(*v["Meep_t_flux_calibrated"]),complex(*v["Meep_r"])
            x=[abs(u)**2-abs(t)**2,np.angle(u*t.conjugate()),abs(z-r),abs(abs(z/r)-1)]
            np.testing.assert_allclose(x,d["comparisons"][i]["dT_phase_dr_rel"])
            self.assertEqual(d["comparisons"][i]["pass_meep"],np.all(np.abs(x)<=[.02,.08,.01,.25]))

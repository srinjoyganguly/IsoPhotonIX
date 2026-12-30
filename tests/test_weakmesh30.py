from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import measure_weakmesh30 as z
from scripts.review_weakgrid30 import face


class Reference(unittest.TestCase):
    def test_bilateral_face(self):
        a,b=6.13,5.96
        r=.003+.009j
        t=.97-.012j
        def pair(x):
            return [x.real,x.imag]
        rows=[dict(Meep_r=pair(r*np.exp(2.5j*k)),Meep_t=pair(t*np.exp(1.25j*(a+b))),
                   calibrated_modal_T=.947) for k in (a,b)]
        data=dict(third_channel=rows,apertures={5.:dict(straight=[dict(beta_measured_per_um=v) for v in (a,b)])})
        for i in (0,1):
            np.testing.assert_allclose(face(data,i),[r,t,.947],atol=1e-15,rtol=0)

    def test_admission(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"receipt.json"
            raw=p.with_name("fields.npz")
            raw.write_bytes(b"fixture")
            cases=[dict(admitted=True,gates=dict(field=True),band=i,light_line_surplus=s)
                   for i,s in enumerate((0.,.01,-.01))]
            z.m.save(p,dict(candidates=cases,fields_sha256=z.m.sha(raw)))
            self.assertEqual(z.admitted(p),[1])
            raw.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Changed native fields"):
                z.admitted(p)

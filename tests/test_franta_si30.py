import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import score_franta_si30 as s


class Franta(unittest.TestCase):
    def test_vacuum(self):
        r,t = s.film(np.ones_like(s.W,dtype=complex))
        np.testing.assert_allclose([r,t],[r*0,np.exp(.7j*np.pi/s.W)],atol=1e-13,rtol=0)

    def test_masks(self):
        n = np.array([3+.001j])
        self.assertEqual(s.grade(n+.02+.001j,n)[0],"7")
        for bad in (n.conj(),n*np.nan):
            with self.assertRaises(ValueError):
                s.grade(bad,n)
        a = np.ones((2,11),complex)
        a[0] *= .001
        b = -a
        b[1] = a[1]*np.exp(.061j)
        self.assertEqual(s.grade(a,b)[0],"a"*11)
        b[1] = 1
        self.assertEqual(s.grade(a,b)[0],"0"*11)

    def test_evidence(self):
        d = json.loads(gzip.decompress((s.run.DOC/"franta-si30.json.gz").read_bytes()))
        self.assertEqual(d["script"],s.run.digest(Path(s.__file__)))
        self.assertEqual(d["freeze"],s.run.digest(s.run.FROZEN))
        self.assertEqual(d["rising"],[True,True])
        rows = d["rows"]
        for k in "JS":
            for i in range(4):
                primary,alt = rows[k+str(i)]
                self.assertEqual([m[0] for m in primary],alt)
        self.assertEqual([[r[0].count("0") for r in rows["S"+str(i)][0][-2:]]
                          for i in range(4)],[[11,11],[8,6],[6,5],[11,11]])

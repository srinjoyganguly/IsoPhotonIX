"""Reproduce uncertainty bounds with a finer, independently formulated film."""
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from scripts import film_si30 as f


class CoherentFilm(unittest.TestCase):
    def test_zero_thickness_and_quarter_wave(self):
        for solver in (f.independent,f.series):
            np.testing.assert_allclose(solver(2+.1j,0),[0,1,0,1,0],atol=1e-15)
            np.testing.assert_allclose(solver(2,f.LAMBDA/8),[-.6,.8j,.36,.64,0],atol=1e-15)

    def test_finer_characteristic_matrix(self):
        doc = json.loads(gzip.decompress((f.DOC/"film-si30.json.gz").read_bytes()))
        self.assertEqual(doc["protocol"],f.digest(f.PLAN))
        self.assertEqual(doc["forecast"],f.digest(f.FORECAST))
        self.assertEqual(doc["code"]["film_si30.py"],f.digest(Path(f.__file__)))
        self.assertEqual(len(doc["models"]),6)
        h = f.THICK[:,None]+np.linspace(-.13,.13,16385)
        for key,row in doc["models"].items():
            n = complex(*row["index"])
            phase = 2*np.pi*n*h/.633
            T = abs(2/(2*np.cos(phase)-1j*(n+1/n)*np.sin(phase)))**2
            rel = T/f.TARGET[:,None]-1
            np.testing.assert_allclose(rel[:,8192],row["relative_T_error"],atol=1e-12,rtol=0)
            self.assertLessEqual(row["solver_error"],1e-12)
            low,high = row["common_minimax"]
            self.assertTrue(low<=abs(rel).max(0).min()<=high)
            mask = (rel.min(1)<=0)&(rel.max(1)>=0)
            self.assertEqual("".join(str(int(x)) for x in mask),row["thickness"])
            self.assertFalse(any(a and b=="0" for a,b in zip(mask,row["independent_phase"])))
            if key=="J_refined":
                self.assertFalse(row["qualified"])
                self.assertTrue(mask.all())
                self.assertGreater(low,.0247)

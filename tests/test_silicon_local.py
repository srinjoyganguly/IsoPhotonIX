import gzip
from itertools import product
import json
from math import comb
from pathlib import Path
import unittest

from scripts import score_silicon_local as s


class SiliconWindows(unittest.TestCase):
    def test_frozen_predictions_and_failures(self):
        d = json.load(gzip.open(s.DOC/"silicon-local.json.gz"))
        self.assertEqual(d["review"],s.digest(Path(s.__file__)))
        fc = s.load(s.FORECAST,d["forecast"])
        plan = json.loads(s.checked(s.fc.PLAN,fc["plan"]))
        self.assertEqual(d["bounds"],s.bounds(s.load(s.DOC/"silicon-reserved.json.gz",plan["prior"])))
        pred = {tuple(p["band"]):dict(zip(p["test"],p["nk"],strict=True)) for p in fc["forecasts"]}
        for a,b,*parts in plan["bands_nm"]:
            row = d["bands"][str(a)]
            self.assertEqual(row["improved"],a==450)
            nm = row["nm"]
            self.assertEqual(nm,list(range(a+5,b,15)))
            for lo,hi in parts:
                self.assertFalse(set(s.fc.split(lo,hi)[0])&set(nm))
            bands = [s.owner(parts,w) for w in nm]
            for label,windows in [(f"{a}-{b}",[(a,b)]*len(nm)),("local",bands)]:
                flags = []
                for w,p,(n,k) in zip(nm,windows,row["observed"],strict=True):
                    x,y = pred[tuple(p)][w]
                    flags.append([abs(n-x)<=.01,abs(k-y)<=.0005,abs(1-y/k)<=.15])
                self.assertEqual(row["results"][label]["passes"],flags)
                self.assertFalse(all(map(all,flags)))

    def test_polynomial_identity_at_unisolvent_grid(self):
        r,weights = s.certificate()
        self.assertLessEqual(max(weights),0)
        def B(i,n,x):
            return comb(n,i)*x**i*(1-x)**(n-i)
        for x,y in product([s.Q(i,4) for i in range(5)],[0,s.Q(1,2),1]):
            def denominator(w):
                t = x*s.Q(74000,101*w)**2
                return (1-t)**2+s.Q(9,100)*y*t
            a,b,c = map(denominator,[775,805,820])
            value = sum(k*B(i//3,4,x)*B(i%3,2,y) for i,k in enumerate(weights))
            self.assertEqual(value,a*b*c*((1+r)/b-r/a-1/c))
        self.assertLess(r,1)

    def test_endpoint_enumeration(self):
        d = json.load(gzip.open(s.DOC/"silicon-local.json.gz"))["bounds"]
        r = d["r"]
        for key,rows in [
            ("775-805-820",[(-775*r,3.699,.007),(805*(1+r),3.676,.007),(-820,3.666,.005)]),
            ("715-730",[(-715,3.756,.009),(730,3.738,.011)])]:
            for case,p in (("printed",0),("half_digit",.0005)):
                def minimum(error):
                    return min(sum(w*(n+i*(.01+p))*(k+j*(error+p))
                                   for (w,n,k),(i,j) in zip(rows,signs))
                               for signs in product(product((-1,1),repeat=2),repeat=len(rows)))
                rule = d["tests"][key][case]
                self.assertAlmostEqual(minimum(rule["necessary_max_abs_k"]),0,places=11)
                self.assertEqual(minimum(.0005)>0,rule["excluded"])

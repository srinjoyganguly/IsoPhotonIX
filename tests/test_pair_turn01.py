"""Independent real-block fit and immutable comparisons for the loaded trains."""
import cmath
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np


class Fits(unittest.TestCase):
    def test_orders(self):
        root=Path(__file__).resolve().parents[1]
        ev=root/"docs/verification"
        def load(name):
            return json.loads(gzip.decompress((ev/(name+".json.gz")).read_bytes()))
        report=load("pair-turn01")
        for k,p in (("prior",ev/"turn01.json.gz"),("tail",ev/"tail01.json.gz"),
                    ("plan",ev/"pair-turn01.md"),("code",root/"scripts/pair_turn01.py")):
            self.assertEqual(sha256(p.read_bytes()).hexdigest(),report[k])
        blocks=load("tail01")["blocks"]
        prior=load("turn01")["raw"]
        self.assertEqual(len(report["results"]),6)
        for key,d in report["results"].items():
            m,n=map(int,key.split("-"))
            picked=[]
            for case,row in prior.items():
                for j in range(3):
                    for shift,parts in enumerate(blocks[case]):
                        prompt,*z,tail=[complex(*v) for v in parts[j]]
                        matrix=np.array([z[i:i+m] for i in range(n-m)])
                        real=np.block([[matrix.real,-matrix.imag],[matrix.imag,matrix.real]])
                        b=np.array(z[m:n])
                        a=np.linalg.lstsq(real,np.r_[b.real,b.imag],rcond=None)[0]
                        co=a[:m]+1j*a[m:]
                        fitted=z[:n]
                        for i in range(n,35):
                            fitted.append(sum(v*c for v,c in zip(fitted[-m:],co,strict=True)))
                        y=prompt+sum(fitted)
                        full=complex(*row["full"][j])
                        err=max(abs(u-v) for u,v in zip(z,fitted,strict=True))
                        power=abs(y)**2-abs(full)**2
                        phase=cmath.phase(y/full)
                        ok,stats,e,p,h,flags=d["cases"][case][3*j+shift]
                        self.assertEqual(ok,row["eligible"][j])
                        np.testing.assert_allclose([err,power,phase],[e,p,h],atol=1e-10,rtol=0)
                        radii=abs(np.roots([1,*(-co[::-1])]))
                        np.testing.assert_allclose([min(radii),max(radii)],stats[1:3],rtol=0,atol=1e-10)
                        stable=min(radii)>0 and max(radii)<1
                        self.assertGreaterEqual(stats[0],1e-6)
                        if stable:
                            self.assertLessEqual(stats[3],1e-8)
                        self.assertEqual(flags,[stable,max(err,abs(tail))<=.005,abs(power)<=.02,
                                                min(abs(y),abs(full))>=.02 and abs(phase)<=.10])
                        if ok:
                            picked.append([1,*flags,all(flags)])
            self.assertEqual([sum(col) for col in zip(*picked)],d["score"])
            self.assertEqual(d["score"][-1],{1:{8:18,12:21,16:33},2:{8:36,12:45,16:45}}[m][n])

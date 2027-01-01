import unittest

import numpy as np
from scripts import two_mode_weak01 as q


class ConditionalCircuit(unittest.TestCase):
    def test_completion(self):
        v = np.tile([0., .8j, 0., .3], (3,1))
        r = np.tile([0., .5j], (3,1))
        x, s = q.half(v, r)
        q.same(s, np.sqrt(.98))
        q.same(q.transpose(x[:,:,:2]).conj()@x[:,:,2:], 0.)
        self.assertGreater(q.half(v, r, True)[1].min(), 1.)
        with self.assertRaises(ValueError):
            q.half(v*0, r)

    def check_closed_form(self, mesh, sample, rows):
        raw = q.packet("circuit01-half")["rows"]
        ratio = q.packet("circuit01-lorentz")["rows"][mesh]["forecast"]["mirror"]["ratio"]
        refs = q.targets(int(mesh))
        for tag,cases in rows.items():
            def terms(k, sign):
                t = q.column(sample["c"][k]).T
                if not tag.startswith("raw"):
                    t *= np.sqrt(ratio)
                if tag=="fundamental":
                    t[2:] = 0.
                a,b = t[1]+sign*t[0],t[3]-sign*t[2]
                r = q.column(raw[f"{mesh}-{k}"]["s"])[:,2:4]
                u = r[:,1]+sign*r[:,0]
                d = 0 if tag.endswith("zero") else -u.conj()/(abs(a)**2+abs(b)**2)
                return a,b,u,d

            for case,row in cases.items():
                modes = []
                for s in (1,-1):
                    a,b,r,d = terms(case[0],s)
                    x,y,_,e = terms(case[1],s)
                    g = s*(a*x-b*y) if tag=="swapped" else a*x+b*y
                    t = g/(1-d*e*g*g)
                    modes.append(np.stack([t,r+e*g*t],axis=1))
                p,n = modes
                out = np.stack([p-n,p+n],axis=-1).reshape(3,4)/2
                q.same(out,refs[case]+q.column(row["signed_error"]))

    def test_report_and_controls(self):
        data = q.records()
        counts = []
        for key, sample in data.items():
            rows = q.evaluate(int(key), sample)
            self.check_closed_form(key, sample, rows)
            score = q.assessment(sample, rows)
            self.assertTrue(score["conditional"])
            self.assertFalse(score["pure_odd"])
            n = score["network"]
            counts.append([n[k]["passed"][0] for k in q.TAGS])
            for case, trial in rows["raw_zero"].items():
                if case!="SS":
                    self.assertEqual(trial["dagger"], "ffffff")
            self.assertGreater(n["raw"]["misses"][1], 0)
            self.assertEqual(n["power_zero"]["misses"][0], {"16":2,"20":1,"24":0}[key])
            if key=="24":
                self.assertAlmostEqual(n["power"]["rms"],.0134172952176785,places=11)
                self.assertEqual(n["fundamental"]["mixed"],"fppfpf")
            sample["incident"][0][0] = .061
            self.assertFalse(q.assessment(sample, rows)["conditional"])
        q.same(np.sum(counts, axis=0), [84,84,84,84,62,0])

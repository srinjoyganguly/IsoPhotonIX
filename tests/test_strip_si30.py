import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import strip_si30 as strip, score_strip_si30 as score
from scripts import tidy_strip_si30 as sdk, score_tidy_strip_si30 as external


class GuidedTransfer(unittest.TestCase):
    def test_plane_wave_dissipation_and_sign(self):
        n,k,w=3.5,.005,.81
        e=np.zeros((3,4,3),complex)
        h=np.zeros_like(e)
        e[1],h[2]=1j,1j*complex(n,k)
        eps=np.full(e.shape,complex(n,k)**2)
        self.assertAlmostEqual(strip.material(dict(E=e,H=h),eps,w),4*np.pi*k/w)
        with self.assertRaises(ValueError):
            strip.material(dict(E=e,H=-h),eps,w)

    def test_missing_file_cannot_initiate_solve(self):
        from unittest.mock import patch
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy mode checkpoint validation')
        with tempfile.TemporaryDirectory() as td, patch.object(strip,'quartet',side_effect=AssertionError):
            path=Path(td)
            for i in range(32):
                (path/f'{i}.json.gz').touch()
            with self.assertRaises(ValueError):
                score.score(path)
            self.assertEqual(len(list(path.iterdir())),32)

    def test_external_grid(self):
        for r in (80,100):
            depth=int(np.ceil(.18*r-1e-10))
            for face in (.25,.11):
                u=sdk.edges(r,face)
                np.testing.assert_array_equal(u,-u[::-1])
                self.assertIn(face,u)
                self.assertLessEqual(max(np.diff(u)),1/r+1e-14)
                self.assertAlmostEqual(u[depth],-1.02)
                self.assertAlmostEqual(u[-1-depth],1.02)

    def test_matching_rejects_wrong_magnetic_sign(self):
        a=np.zeros((2,4,3,4),complex)
        a[0,1]=a[0,2]=a[1,0]=a[1,3]=1.
        ix,sim,gap=external.match(1j*a[::-1],a)
        np.testing.assert_array_equal(ix,[1,0])
        np.testing.assert_allclose([sim,gap],1)
        b=a.copy()
        b[:,2:]*=-1
        self.assertLess(max(external.match(b,a)[1]),.95)

    def test_native_record(self):
        path=strip.RULE.with_name('strip-si30.json.gz')
        self.assertEqual(strip.sha(path),json.loads(sdk.PLAN.read_bytes())['native_report_sha256'])
        info=json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(strip.sha(strip.RULE),info['rule'])
        self.assertEqual(strip.sha(strip.__file__),info['worker'])
        self.assertEqual(len(set(info['checkpoints'])),32)
        self.assertEqual(len(info['results']),4)
        for case in info['results'].values():
            self.assertTrue(case['eligible'])
            self.assertTrue(all(x[1] for x in case['worst_and_pass'].values()))
            self.assertGreater(np.min(case['central_minimum_grid_pairs']),.05)

    def test_crossed_materials_and_failed_binary_gate(self):
        from scripts import cross_strip_si30
        def receipt(arm):
            return json.loads(gzip.decompress(strip.RULE.with_name('strip-si30-'+arm+'.json.gz').read_bytes()))
        pair=receipt('cross')
        self.assertEqual(pair['worker'],strip.sha(cross_strip_si30.__file__))
        self.assertEqual(pair['plan'],strip.sha(strip.RULE.with_name('strip-si30-cross.json')))
        self.assertEqual(len(pair['results']),4)
        for test in pair['results'].values():
            self.assertTrue(test['passed'])
            self.assertLessEqual(test['max_fixed_k'],.002)
            self.assertTrue(all(min(v[1] for v in row['central_minimum_grid_pairs'])>.02
                                for row in test['fixed_n']))
        trial=receipt('tidy')
        for key,file in (('worker',sdk.__file__),('native_review',score.__file__),('code',external.__file__),
                         ('plan',sdk.PLAN)):
            self.assertEqual(trial[key],strip.sha(file))
        self.assertEqual(len(set(trial['receipts'])),32)
        self.assertEqual(set(trial['results']),{'810','830'})
        for test in trial['results'].values():
            self.assertTrue(test['matched'])
            self.assertFalse(test['eligible'])
            self.assertIsNone(test['qualified_split'])
            failures={k for k,(_,passed) in test['worst_and_pass'].items() if not passed}
            self.assertEqual(failures,{'index','lossless'})

    def test_each_component_integrates_the_physical_section(self):
        from scripts.tensor_strip_si30 import fractions
        for r in (80,100):
            for key in "xyz":
                area=1.
                for axis,a in (("y",.25),("z",.11)):
                    edges=sdk.edges(r,a)
                    x,w,h=fractions(edges,key==axis,a)
                    self.assertTrue((np.diff(x)>0).all() and np.all((w>=0)&(w<=1)))
                    self.assertAlmostEqual(h.sum(),2.4)
                    self.assertAlmostEqual(w@h,2*a)
                    area*=w@h
                self.assertAlmostEqual(area,.11)

    def test_tensor_representation_and_search_separately(self):
        from scripts import tensor_strip_si30 as t
        self.assertEqual(strip.sha(t.PLAN),t.PIN)
        ids=set()
        for arm in ("core","pair"):
            data=json.loads(gzip.decompress(t.PLAN.with_name("strip-si30-"+arm+".json.gz").read_bytes()))
            self.assertEqual((data["worker"],data["plan"],data["arm"]),(strip.sha(t.__file__),t.PIN,arm))
            self.assertEqual(len(data["checkpoints"]),32)
            ids.update(data["checkpoints"])
            self.assertLessEqual(data["maximum_tensor_error"],2e-5)
            self.assertEqual(set(data["results"]),{"810","830"})
            for v in data["results"].values():
                self.assertTrue(v["matched"] and v["index_improved"])
                misses={k for k,(_,ok) in v["worst_and_pass"].items() if not ok}
                self.assertEqual(misses,{"lossless"} if arm=="core" else set())
                self.assertIs(v["qualified_split"],None if arm=="core" else True)
                self.assertIs(v["eligible"],arm=="pair")
        self.assertEqual(len(ids),64)

    def test_external_only_search_preserves_both_branches(self):
        from scripts import centred_strip_si30 as c
        self.assertEqual(strip.sha(c.PLAN),c.PIN)
        p=json.loads(c.PLAN.read_bytes())
        self.assertEqual(strip.sha(c.t.__file__),p["worker"])
        self.assertEqual(strip.sha(c.PLAN.with_name("strip-si30-core.json.gz")),p["core"])
        row=json.loads(gzip.decompress(c.PLAN.with_name("strip-si30-centred.json.gz").read_bytes()))
        self.assertEqual((row["worker"],row["plan"]),(strip.sha(c.__file__),c.PIN))
        self.assertEqual(len(set(row["checkpoints"])),32)
        self.assertEqual(len(row["seed_match"]),8)
        self.assertTrue(all(a and b>=.95 and d>=.2 for a,b,d in row["seed_match"]))
        self.assertTrue(row["passed"])
        binary=json.loads(gzip.decompress(c.PLAN.with_name("strip-si30-tidy.json.gz").read_bytes()))
        for key in ("810","830"):
            result=row["results"][key]
            metrics=result["worst_and_pass"]
            self.assertTrue(result["matched"] and result["eligible"] and result["qualified_split"])
            self.assertTrue(all(v[1] for v in metrics.values()))
            self.assertLessEqual(metrics["lossless"][0],1e-10)
            self.assertLessEqual(metrics["index"][0],.005)
            self.assertLess(metrics["index"][0],binary["results"][key]["worst_and_pass"]["index"][0])
            delta=np.array(result["raw_delta_if_matched"])
            self.assertEqual(delta.shape,(2,2,2))
            self.assertGreater(delta.min(),.02)

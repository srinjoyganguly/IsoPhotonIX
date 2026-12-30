import unittest

from scripts.fine_guide import admit, inputs, next_size


class OfflineMeep(unittest.TestCase):
    def test_frozen_clock(self):
        from backend.solver_environment import meep_volume_steps, DENSE_GUIDES
        for r,c in inputs().items():
            self.assertNotIn(r,DENSE_GUIDES)
            self.assertEqual(meep_volume_steps(r,60),c['steps']-1)
            self.assertEqual(meep_volume_steps(r,18/.299792458),c['steps'])
            self.assertEqual(c['steps']*.5/r,18.)

    def test_cross_sections_on_a_signed_multilinear_field(self):
        import numpy as np
        from scripts.review_fine_guide import rows
        x=np.arange(-3.125,3.13,.25)
        y=z=np.arange(-1.375,1.38,.25)
        a,b,c=np.meshgrid(x,y,z,indexing="ij")
        trace=rows((x,y,z),3*a+b+2*a*b+c+a*b*c)
        for p in (1.,1.5,2.):
            np.testing.assert_allclose(trace[str(p)],3*p+(1+2*p)*np.linspace(-1,1,101),atol=1e-14)

    def test_clock_rejects_changes_to_frozen_parent(self):
        import copy
        import gzip
        import json
        from scripts.review_fine_guide import BASE,gpu_clock
        row=json.loads(gzip.decompress(BASE.read_bytes()))["cases"][-1]["gpu"]
        gpu_clock(row,40)
        for k,v in (("platform","cpu"),("steps",1439),("dt_seconds",1e-16),
                    ("cells",100),("device","cuda:1"),("pml_cells",3),
                    ("precision","single"),("processes",2)):
            changed=copy.deepcopy(row)
            changed['timing' if k in row['timing'] else 'backend'][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):
                gpu_clock(changed,40)

    def test_headroom(self):
        limits=dict(host=12288,device=10240,disk=4096)
        admit(limits)
        for k in limits:
            with self.assertRaises(ValueError):
                admit(dict(limits,**{k:limits[k]-1}))

    def test_stop_if_either_memory_forecast_is_too_high(self):
        record=dict(peak_kib=3000*1024,peak_board_mib=5000,baseline_mib=2000)
        next_size(record)
        for k,v in (('peak_kib',3200*1024),('peak_board_mib',5200),('baseline_mib',5000)):
            with self.assertRaises(ValueError):
                next_size(dict(record,**{k:v}))

    def test_offline_evidence(self):
        import gzip
        import hashlib
        import json
        from scripts.review_fine_guide import BASE, gpu_clock

        raw = BASE.with_name("meep-fine.json.gz").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "0a5bba65621a289173202c880895d92eebd519de42db59358ccb9995de400416")
        report = json.loads(gzip.decompress(raw))
        self.assertTrue(report["mesh_pass"] and report["native_cuda_parity"])
        self.assertEqual(set(report["mesh"]), {"40-44", "40-48", "44-48"})
        for pair in report["mesh"].values():
            self.assertEqual(set(pair), {"axis", "1.0", "1.5", "2.0"})
            for line in pair.values():
                self.assertTrue(line["passed"])
                for k in ("trace", "mean_square"):
                    self.assertTrue(0 <= line[k] <= 0.05)
        runs = set()
        for r in (44, 48):
            entry = report["cases"][str(r)]
            g = entry["gpu"]
            self.assertEqual(set(g["arrays"]), set("Dielectric Ex Ey Ez Hx Hy Hz x y z downstream".split()))
            self.assertGreater(g["arrays"]["downstream"], 1e-6)
            self.assertEqual(g["arrays"], entry["cpu"]["arrays"])
            self.assertEqual(g["backend"]["fallback_steps"], 0)
            self.assertEqual((g["backend"]["uploads"], g["backend"]["downloads"]), (1, 1))
            runs.add(gpu_clock(g, r))
        self.assertEqual(len(runs), 2)
        next_size(report["cases"]["44"]["gpu"])

    def test_next_mesh_clock_and_baseline_ledger(self):
        import json
        import gzip
        from scripts import fine52 as f
        from backend.solver_environment import meep_volume_steps, DENSE_GUIDES
        c=f.case()
        self.assertNotIn(52,DENSE_GUIDES)
        self.assertEqual(c['steps'],1872)
        self.assertEqual(meep_volume_steps(52,60),1871)
        self.assertEqual(c['steps']*.5/52,18.)
        p=json.loads(gzip.decompress(f.BASE.read_bytes()))
        keys={int(k):v for k,v in p["cases"].items()}
        self.assertTrue(f.baseline_matches(dict(p,cases=keys)))
        self.assertFalse(f.baseline_matches(dict(p,cases={**keys, "44":keys[44]})))
        self.assertFalse(f.baseline_matches(dict(p,cases=keys,mesh_pass=False)))
        keys[48]["gpu"]["backend"]["fallback_steps"]=1
        self.assertFalse(f.baseline_matches(dict(p,cases=keys)))

    def test_larger_grid_is_offline_only(self):
        import json
        import gzip
        from scripts import fine52 as f
        data=json.loads(gzip.decompress(f.BASE.with_name("meep-52.json.gz").read_bytes()))
        self.assertEqual(data["parent"],f.d.digest(f.BASE))
        cpu,gpu=data["cpu"],data["gpu"]
        for row in (cpu,gpu):
            self.assertEqual(row["identity"]["case"],f.case())
            self.assertEqual(row["steps"],1872)
        f.d.compare(cpu,gpu)
        f.s.admit(gpu["free_mib"])
        self.assertTrue(f.review.gpu_clock(gpu,52))
        self.assertEqual(set(data["mesh"]),{"40","44","48"})
        self.assertTrue(data["mesh_pass"])
        for group in data["mesh"].values():
            self.assertEqual(set(group),{"axis","1.0","1.5","2.0"})
            for v in group.values():
                self.assertTrue(v["passed"] and max(v["trace"],v["mean_square"])<=.05)

    def test_signed_volume(self):
        import numpy as np
        from scripts.volume52 import score
        b = np.arange(24.).reshape(3,2,2,2)
        self.assertEqual(score(-b,b),(2.,0.,False))
        self.assertFalse(score(1.03*b,b)[2])
        self.assertTrue(score(1.01*b,b)[2])
        for field in (b*0, b*np.nan, b[:1]):
            with self.assertRaises(ValueError):
                score(b,field)

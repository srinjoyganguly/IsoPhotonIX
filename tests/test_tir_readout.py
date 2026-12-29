import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest


class EdgeReadouts(unittest.TestCase):
    def test_all_held_samples_and_decisions(self):
        root = Path(__file__).resolve().parents[1]
        doc = root/"docs/verification"
        d = json.loads(gzip.decompress((doc/"tir-readout.json.gz").read_bytes()))
        for key,file in (("protocol",doc/"tir-readout-protocol.json"),("control",doc/"tir-rotation.json.gz"),
                         ("reduction",root/"scripts/review_tir_readout.py"),
                         ("acquisition",root/"scripts/measure_tir_readout.py")):
            self.assertEqual(d[key],hashlib.sha256(file.read_bytes()).hexdigest())
        self.assertEqual([r["samples"] for r in d["edges"]],[160,160])
        for r in d["edges"]:
            self.assertTrue(r["passed"])
            self.assertLessEqual(max(*r["max_errors"],r["pml_delta"]),1e-8)
            self.assertGreater(min(r["bulk_min"],r["constant_min"]),1e-8)
        self.assertEqual(sum(r["owned"] for r in d["stages"]),5700)
        for field,expected in (("comparisons",8),("stages",12)):
            rows = d[field]
            self.assertEqual(len({(r["case"],r["pose"],r["mesh"]) for r in rows}),expected)
            for r in rows:
                scalar = r["pose"]=="y--" and r["case"]=="TIR"
                if field=="stages":
                    self.assertEqual(r["scalar_pass"],scalar)
                    self.assertLessEqual(max(r["inverse_error"],r["forecast_error"]),1e-8)
                    self.assertLessEqual(max(r["relative_EH"]),1e-6)
                else:
                    self.assertTrue(r["same"] and r["optics"])
                    self.assertEqual((r["original"],r["qualified"],all(r["gates"].values())),(scalar,)*3)

    @unittest.skipUnless(importlib.util.find_spec("meep"),"Meep worker")
    def test_scalar_cannot_replace_material(self):
        from scripts.review_tir_readout import predict
        for axis in (0,1):
            a = predict([4.,4.,4.],axis,.75)
            self.assertEqual(a[axis],.25)
            self.assertEqual(a[2],.4375)
            self.assertAlmostEqual(a[3],8/3)
            self.assertEqual(predict([4.]*3,axis,1.)[3],4.)

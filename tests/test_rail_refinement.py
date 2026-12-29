"""The blind forecast, raw phase gate and pair diagnostic are distinct claims."""
import gzip
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import measure_rail_fem as fem
from scripts.measure_rail_refinement import ARCHIVE, checked, digest, experiment, rail, receipt
from scripts.review_rail_refinement import compare, forecast, recover, reference


class RailRefinement(unittest.TestCase):
    def setUp(self):
        self.spec, self.parent, self.lanes = experiment()
        self.scale = 2*pi*19/1.55

    def test_disjoint_controls_and_translations(self):
        self.assertEqual(list(map(len, self.lanes)), [7]*4)
        cases = {c for lane in self.lanes for c in lane}
        self.assertEqual(len(cases), 28)
        self.assertEqual({(c.mesh, c.periods) for c in cases if c.uniform},
                         {(44, 1), (44, 2), (48, 1), (48, 2)})
        for c in cases:
            cfg = rail.setup(c, self.spec)
            self.assertFalse(cfg["mirror"])
            if not c.uniform:
                self.assertEqual(cfg["center_um"], [0, 1.25, c.offset/c.mesh])
                self.assertEqual(cfg["cell_um"], [1/c.mesh, 7, 4])

    def test_checksum_before_resume(self):
        case = self.lanes[-1][-1]
        with TemporaryDirectory() as name:
            folder = Path(name)
            raw = folder/"traces.npz"
            raw.write_bytes(b"test")
            row = dict(**rail.setup(case, self.spec), raw_sha256=digest(raw), solver="Meep 1.35.0",
                       target="CPU", affinity=[1], dt_um_c=.5/case.mesh, steps=392*case.mesh)
            path = folder/"stage.json"
            path.write_text(json.dumps(row))
            _, identity = receipt(folder, case, self.spec)
            (folder/"extension.json").write_text(json.dumps(identity))
            checked(folder, case, self.spec)
            path.write_text(json.dumps(dict(row, affinity=[0])))
            with self.assertRaises(ValueError):
                checked(folder, case, self.spec)

    def test_missing_gates_and_brackets(self):
        rows = {c: dict(fits_per_um=[[0., .645+.25*(c.k-1.675)]], gates={"probe": True})
                for lane in self.lanes for c in lane}
        controls, indices = recover(rows, self.spec, self.parent)
        self.assertTrue(all(r["eligible"] for r in indices))
        rows[self.lanes[0][0]]["gates"]["probe"] = False
        rows[self.lanes[0][-1]]["fits_per_um"][0][1] = .64
        controls, indices = recover(rows, self.spec, self.parent)
        self.assertFalse(controls[44]["passed"])
        self.assertEqual([i["eligible"] for i in indices], [False]*5+[True]*3)

    def test_separate_predictions_and_diagnostic(self):
        old = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
        source = {r["offset_cells"]: r["index"] for r in old["indices"]
                  if r["mesh"] == 32 and r["domain"] == "original"}
        ref = old["diagnostic_FEM_index"]
        n = {(m, q): ref+(32/m)**2*(source[(q+m/8) % 1]-ref)
             for m in (32, 36, 40, 44, 48) for q in source}
        results = forecast(n, ref, self.spec, self.scale, .12)
        for m, predicted in ((44, -.58684), (48, .49311)):
            self.assertTrue(results[m]["passed"])
            self.assertAlmostEqual(results[m]["predicted_shift_rad"], predicted, places=5)
        raw, diag = compare(n, ref, self.spec, self.scale, .12)
        self.assertEqual(len(raw), 20)
        self.assertFalse(raw["range/44"]["passed"])
        self.assertFalse(raw["FEM/48/0"]["passed"])
        self.assertFalse(diag["comparisons"]["range/40-44"]["passed"])
        for pair in ("36-44", "40-48"):
            for value in diag["indices"][pair]:
                self.assertAlmostEqual(value, ref, places=13)
        n[44, 0] = None
        raw, diag = compare(n, None, self.spec, self.scale, .12)
        self.assertIsNone(raw["range/44"]["passed"])
        self.assertIsNone(raw["FEM/48/0"]["passed"])
        self.assertIsNone(diag["comparisons"]["pairs/0"]["passed"])
        self.assertIsNone(forecast(n, ref, self.spec, self.scale, .12)[44]["passed"])

    def test_conforming_reference(self):
        rows = [dict(neff=2.55, core_area_um2=.125, quasi_te_fraction=.95) for _ in fem.CASES]
        self.assertEqual(reference(rows, 2.5502)["index"], 2.55)
        self.assertIsNone(reference(rows[:2], 2.55)["index"])
        self.assertIsNone(reference(rows, 2.5506)["index"])
        rows[1]["quasi_te_fraction"] = .79
        self.assertIsNone(reference(rows, 2.55)["index"])

    def test_staggered_coefficients_by_distance_to_face(self):
        from scripts import check_rail_tensor as tensor
        cuts = json.loads(gzip.decompress(Path("docs/verification/circuit-rail-tensor.json.gz").read_bytes()))
        self.assertEqual(cuts["protocol_sha256"], digest(tensor.PROTOCOL))
        self.assertEqual(cuts["worker_sha256"], digest(Path(tensor.__file__)))
        self.assertEqual(len(cuts["cuts"]), 120)
        a, b = 3.48**2, 1.45**2
        for key, cut in cuts["cuts"].items():
            m, q, component, axis = key.split("/")
            i, j = "xyz".index(component[-1]), "xyz".index(axis)
            width, centre = (.5, 1.25*int(m)) if j == 1 else (.25, float(q))
            self.assertTrue(cut["passed"])
            volume = 0.
            for site, real, imag in zip(cut["sites_half_cells"], cut["real"], cut["imag"], strict=True):
                self.assertEqual([v % 2 for v in site], [int(i == k) for k in range(3)])
                distance = abs(site[j]/2-centre)-width*int(m)/2
                p = min(1., max(0., .5-distance))
                for k in range(3):
                    eps = a*b/(p*b+(1-p)*a) if i == j else b+p*(a-b)
                    self.assertLessEqual(abs(complex(real[k], imag[k])-int(i == k)/eps), 1e-8)
                volume += p
            self.assertEqual(volume, width*int(m))

    def test_serializable_native_decisions(self):
        from scripts.review_rail_offset import invert
        ks = self.parent["fixed"]["k_cycles_per_um"]
        index = invert([.64, .645, .65], ks, 1.55, .00065)["index"]
        n = {(m, q): index for m in (32, 36, 40, 44, 48) for q in self.spec["offsets_cells"]}
        raw, diagnostic = compare(n, float(index), self.spec, self.scale, .12)
        self.assertTrue(all(row["passed"] is True for row in raw.values()))
        result = forecast(n, float(index), self.spec, self.scale, .12)
        self.assertIs(result[44]["passed"], False)
        json.dumps([raw, diagnostic, result], allow_nan=False)

    def test_held_out_bracket_and_pair_control(self):
        from scripts.check_rail_transfer import assess, forward
        ks = [1.64, 1.675, 1.71]
        self.assertAlmostEqual(forward([.6, .65, .7], ks, 1/.65), ks[1]/.65)
        self.assertIsNone(forward([.6, .65, .7], ks, 1/.6))
        self.assertIsNone(forward([.6, .7, .65], ks, 1/.62))
        cases = rail.registered()[2]+sum(self.lanes, [])
        rows = {c: dict(gates={"test": True}, fits_per_um=[[0, c.k/2.56]]) for c in cases}
        controls = [dict(neff=2.56, core_area_um2=.125, quasi_te_fraction=.99)]*4
        result = assess(self.spec, self.parent, rows, controls, 1.55)
        self.assertTrue(result["matched_pass"])
        self.assertEqual(len(result["comparisons"]), 55)
        rows[self.lanes[1][0]]["gates"]["test"] = False
        self.assertFalse(assess(self.spec, self.parent, rows, controls, 1.55)["matched_pass"])

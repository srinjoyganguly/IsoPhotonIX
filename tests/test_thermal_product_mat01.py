from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from isophotonix import thermal_ellipsometry as thermal
from isophotonix._thermal_report import archive
from isophotonix._thermal_tolerance import minimum_transmission


class MeasuredSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = thermal.example()
        cls.result = thermal.analyse(cls.study, temperature_c=45, vacuum_control=True,
                                     thickness_tolerance_nm=4, minimum_power=.7)

    def test_reference(self):
        data = self.result
        self.assertTrue(data["optical_passed"])
        self.assertFalse(data["secants_passed"])
        self.assertEqual(sum(row["passed"] for row in data["holdouts"]), 60)
        self.assertEqual(Counter(v["quantity"] for v in data["secants"] if v["passed"]),
                         {"n":20, "R":15})
        self.assertEqual(Counter(v["status"] for v in data["thickness"]), {"pass":10,"fail":10})
        self.assertEqual(data["source"]["license"],"CC0-1.0")
        self.assertEqual(len(data["source"]["files"]),5)
        self.assertEqual(thermal.film_spectrum(data["planar_film"])["samples"], data["spectrum"])
        from backend.project import normalize_project
        study = normalize_project(data["vacuum_project"]).compile("film-1")
        self.assertEqual((study.solver,study.device,study.resolution),("meep","cpu",320))
        self.assertEqual(study.interface_sampling,"tangential-cell-average")
        self.assertEqual(study.geometry["materials"][0],data["planar_film"]["material"])

    def test_temperatures_are_reserved(self):
        study = thermal.example()
        study["k"][2] = [.15]*20
        with self.assertRaisesRegex(ValueError, "source"):
            thermal.analyse(study)
        study["source"] = "<script>alert(1)</script>"
        result = thermal.analyse(study,vacuum_control=True)
        self.assertEqual(result["spectrum"],self.result["spectrum"])
        self.assertFalse(result["optical_passed"])
        self.assertIsNone(result["planar_film"])
        self.assertIsNone(result["vacuum_project"])
        self.assertTrue(result["vacuum_refusal"])
        with ZipFile(io.BytesIO(archive(study,result))) as z:
            self.assertNotIn("material.json",z.namelist())
            self.assertNotIn("vacuum-control.project.json",z.namelist())
            self.assertNotIn(b"<script>",z.read("report.html"))

    def test_archive(self):
        original = archive(self.study,self.result)
        self.assertEqual(original,archive(self.study,self.result))
        with ZipFile(io.BytesIO(original)) as z:
            for k,h in json.loads(z.read("manifest.json"))["files"].items():
                self.assertEqual(sha256(z.read(k)).hexdigest(),h)
            self.assertEqual(json.loads(z.read("input.json")),self.study)
            for k,n in (("holdouts",60),("secants",240),("spectrum",20),("thickness",20)):
                rows = list(csv.DictReader(z.read(k+".csv").decode().splitlines()))
                self.assertEqual(len(rows),n)
                self.assertNotIn(None,rows[0])

    def test_tiny_weight_retains_optical_signal_but_refuses_native_export(self):
        study = dict(self.study,name="X"*64)
        temp = 25.00001
        data = thermal.analyse(study,temperature_c=temp,vacuum_control=True,
                               thickness_tolerance_nm=4,minimum_power=.7)
        self.assertTrue(data["optical_passed"])
        self.assertIsNone(data["planar_film"])
        self.assertIsNone(data["vacuum_project"])
        self.assertIn("1e-8",data["material_refusal"])
        self.assertEqual(len(data["thickness"]),20)
        for row in data["spectrum"]:
            f = 1/row["wavelength_um"]
            def raw(entry):
                m = entry["material"]
                return m["epsilon_inf"]+sum(p["delta_epsilon"]*p["resonance_per_um"]**2/
                    (p["resonance_per_um"]**2-f**2-1j*p["gamma_per_um"]*f) for p in m["poles"])
            cold,hot = map(raw,data["endpoint_fits"])
            expected = cold+(temp-25)/40*(hot-cold)
            self.assertLess(abs(complex(row["n"],row["k"])**2-expected),1e-12)
        with ZipFile(io.BytesIO(archive(study,data))) as z:
            self.assertNotIn("material.json",z.namelist())
            self.assertNotIn("vacuum-control.project.json",z.namelist())
            self.assertIn(b"25.00001",z.read("report.html"))
            self.assertIn(b"exports are withheld",z.read("report.html"))
        series = thermal._Series.model_validate(study)
        for t,kind in ((25,"lorentz"),(33.123456789,"lorentz"),(64.9999999,"tabulated-nk"),(65,"lorentz")):
            self.assertEqual(thermal._material(series,data["endpoint_fits"],t)["model"],kind)

    def test_guards(self):
        for params in (dict(temperature_c=24),dict(temperature_c=float("nan")),dict(minimum_power=.9),
                       dict(vacuum_control="yes"),dict(thickness_tolerance_nm=225)):
            with self.assertRaises(ValueError):
                thermal.analyse(self.study,**params)
        for value in ([25,35,35,55,65],[25,35,45,55,True],[25,65]):
            with self.assertRaises(ValueError):
                thermal.analyse(dict(self.study,temperature_c=value))
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)/"request.json"
            p.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                thermal._input(p)
            p.write_bytes(b" "*(thermal.MAX_BYTES+1))
            with self.assertRaises(ValueError):
                thermal._input(p)


class ThicknessMinimum(unittest.TestCase):
    def test_interior_and_many_periods(self):
        for length in (.5,109.5):
            result = minimum_transmission(1.,2.,0.,1.,1.,0.,length)
            # A quarter-wave layer between matched half-spaces gives T = 16/25.
            self.assertLessEqual(result["lower"],.64)
            self.assertGreaterEqual(result["upper"],.64)
            self.assertLess(result["upper"]-result["lower"],1e-7)
            self.assertTrue(0 < result["witness_um"] < length)

    def test_matched_and_opaque(self):
        result = minimum_transmission(.5,1.,0.,1.,1.,0.,0.)
        self.assertEqual(result["upper"],1.)
        opaque = minimum_transmission(.5,1.,20.,1.,1.,.01,1000.)
        self.assertEqual(opaque["lower"],0.)
        self.assertLess(opaque["upper"],1e-7)
        with self.assertRaises(ValueError):
            minimum_transmission(.5,1.,-.001,1.,1.,.01,1.)

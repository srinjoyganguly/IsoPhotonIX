"""Physical and reproducibility checks for the coupled synthetic film."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from backend.geometry_draft import evaluate_material
from scripts import thermo_si30 as m


def receipt(kind):
    directory = Path(m.__file__).resolve().parents[1]/"docs/verification"
    data = json.loads(gzip.decompress((directory/("thermo-si30-"+kind+".json.gz")).read_bytes()))
    plan = directory/"thermo-si30-protocol.json"
    if sha256(plan.read_bytes()).hexdigest()!=data["protocol"]:
        raise ValueError("Unregistered result")
    return data


class ThermoOptic(unittest.TestCase):
    def test_domain_and_cold_limit(self):
        for args in [(-1,), (np.nan,), (1.,True), (1.,.01), (1.,0.,9)]:
            with self.assertRaises(ValueError):
                m.Film(*args)
        f = m.Film()
        for t in [[421.],[],[np.nan],["300"],[[300]]]:
            with self.assertRaises(ValueError):
                f.fields(t)
        for i in range(9):
            g = m.Film(0.,bin_index=i)
            out = g.steady(24)
            v = evaluate_material(g.material,float(g.wave))
            np.testing.assert_allclose(out["epsilon"],complex(v["n"],v["k"])**2,atol=1e-13,rtol=0)
            np.testing.assert_array_equal(out["heat_mid_temperature_k"],300.)

    def test_reciprocity_and_local_energy(self):
        f = m.Film()
        t = np.linspace(300.,375.,61)
        a,b = f.fields(t),f.fields(t[::-1])
        self.assertLess(abs(a["t"]-b["t"]),2e-14)
        self.assertGreater(abs(a["r"]-b["r"]),1e-3)
        for data in [a,b]:
            self.assertTrue(np.all(data["epsilon"].imag>0))
            np.testing.assert_allclose(-np.diff(data["face_flux"]),data["mean_density"]/len(t),
                                       rtol=0,atol=1e-13)

    def test_profile_cli_and_local_heat(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"film.npz"
            proc = subprocess.run([sys.executable,"-m","scripts.thermo_si30",str(path),
                                   "--irradiance","2400000000"],check=True,capture_output=True)
            with np.load(path,allow_pickle=False) as z:
                a = z["heat_face_temperature_k"]
                q = z["generation_w_m3"]
                mid = z["heat_mid_temperature_k"]
                h = z["length_m"]/len(mid)
                k = z["conductivity_w_m_k"]
                # Quadratic profile on a uniform source cell.
                np.testing.assert_allclose(mid,(a[:-1]+a[1:])/2+q*h*h/(8*k),rtol=0,atol=1e-10)
                peak = max(a.max(),mid.max())
                self.assertAlmostEqual(float(proc.stdout.split()[3]),peak)
                self.assertAlmostEqual(peak,receipt("steady")["cases"]["high"]["peak_k"],9)
                np.testing.assert_allclose(mid,z["temperature_for_fields_k"],rtol=0,atol=1e-9)

    def test_coupled_controls(self):
        d,r = receipt("steady"),receipt("transient")
        for x in (d,r):
            self.assertTrue(x["passed"])
            self.assertIn(sha256(Path(m.__file__).read_bytes()).hexdigest(),x["code"])
        v = d["cases"]
        self.assertEqual(len(v),7)
        self.assertGreater(v["high"]["A"],v["high_fixed"]["A"])
        self.assertLess(v["blue"]["A"],v["high_fixed"]["A"])
        self.assertTrue(all(a["passed"] for a in v.values()))
        self.assertAlmostEqual(r["tau_s"],1.6e6*(.5e-6)**2/(np.pi**2*1.4),16)
        self.assertGreater(min(r["order"]),.9)
        self.assertLess(r["mesh"],.02)
        self.assertLess(max(max(y["worst"][:3]) for y in r["cases"]),1e-8)

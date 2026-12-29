import unittest
from unittest.mock import patch
from backend.capabilities import capabilities


class RecommendationTruthTests(unittest.TestCase):
    def test_doctor_separates_meep_cuda_probes(self):
        import json
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from isophotonix.cli import main

        def ready(n):
            return dict(available=True,meep_backend=dict(backend_steps=n,fallback_steps=0))

        gpu = dict(solver="meep",device="gpu",device_name="NVIDIA",volume=ready(12),**ready(7))
        def doctor(*flags):
            with TemporaryDirectory() as root, patch("isophotonix._resources.activate_backend",
                    return_value=Path(root)), patch.dict("os.environ"), patch("sys.stdout",StringIO()) as out, patch(
                    "backend.capabilities.capabilities",return_value={"targets":[gpu]}):
                main(["doctor","--data-dir",".",*flags])
                return out.getvalue()

        text = doctor()
        self.assertIn("2D slab probe: ready NVIDIA · 7 CUDA steps",text)
        self.assertIn("3D guide probe: ready NVIDIA · 12 CUDA steps",text)
        gpu["volume"] = dict(available=False,reason="busy")
        self.assertIn("3D guide probe: unavailable busy",doctor())
        self.assertEqual(json.loads(doctor("--json"))["targets"],[gpu])
        gpu.update(available=False,reason="no worker")
        self.assertEqual(doctor().count("unavailable no worker"),2)

    def test_missing_fdtdx_is_not_called_available(self):
        def fake_probe(target):
            solver, device = target
            return {"solver": solver, "device": device, "available": solver == "meep", "reason": "not installed"}
        with patch("backend.capabilities._probe", side_effect=fake_probe), patch("backend.capabilities._cache", None), patch("backend.capabilities._target_cache", {}):
            result = capabilities(refresh=True)
        self.assertIn("FDTDX is currently unavailable", result["recommendation"]["reason"])
        self.assertNotIn("available alternative", result["recommendation"]["reason"])

    def test_no_ready_target_means_no_recommendation(self):
        with patch("backend.capabilities._probe", side_effect=lambda t: {"solver": t[0], "device": t[1], "available": False}), patch("backend.capabilities._cache", None), patch("backend.capabilities._target_cache", {}):
            self.assertIsNone(capabilities(refresh=True)["recommendation"])


    def test_submitting_one_target_probes_only_that_target(self):
        row={"solver":"meep","device":"cpu","available":True}
        with patch("backend.capabilities._target_cache",{}),patch("backend.capabilities._probe",return_value=row) as probe:
            for _ in range(2):
                self.assertEqual(capabilities(target=("meep","cpu"))["targets"],[row])
            probe.assert_called_once_with(("meep","cpu"))

    def test_meep_cuda_has_no_port_claim_or_cpu_label(self):
        from backend.ports_probe import probe_ports
        def only_cuda(t):
            return dict(solver=t[0],device=t[1],available=t==("meep","gpu"))
        with patch("backend.capabilities._probe",side_effect=only_cuda), patch(
                "backend.capabilities._cache",None),patch("backend.capabilities._target_cache",{}):
            rec = capabilities(refresh=True)["recommendation"]
            self.assertEqual(rec["device"],"gpu")
            self.assertIn("Meep CUDA",rec["reason"])
        with self.assertRaises(ValueError):
            probe_ports("meep","gpu")

    def test_meep_readiness_requires_native_step_proof(self):
        import json
        from backend.capabilities import _probe
        from types import SimpleNamespace
        process = SimpleNamespace(returncode=0,stdout='PROBE_JSON={"available":true,"actual_platform":"gpu"}')
        with patch("backend.capabilities.interpreter",return_value="worker"), patch(
                "backend.capabilities.subprocess.run",return_value=process):
            self.assertFalse(_probe(("meep","gpu"))["available"])
            stats = dict(name="cuda", backend_steps=1, fallback_steps=0, uploads=1, downloads=1,
                         precision="double", processes=1, allow_cpu_fallback=False)
            proof = dict(available=True, version="1.37.0", actual_platform="gpu", actual_device="cuda:0",
                         device_name="NVIDIA test", field_max_abs=0.1, meep_backend=stats, time_steps=1)
            for change in ({}, dict(version=None), dict(field_max_abs=None), dict(field_max_abs=0.0),
                           dict(field_max_abs=float("nan")), dict(field_max_abs=True)):
                process.stdout = "PROBE_JSON="+json.dumps({**proof, **change})
                self.assertEqual(_probe(("meep","gpu"))["available"], not change)

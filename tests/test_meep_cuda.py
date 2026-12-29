"""Placement and receipt checks only. No mock is numerical acceptance evidence."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from backend.adapters import meep_adapter as slab
from backend.probe import probe


class MeepCuda(unittest.TestCase):
    def test_recorded_slab_controls_match_registered_inputs_and_exported_bytes(self):
        import gzip
        import json
        from backend.model import WaveguideConfig
        from backend.solver_environment import native_target_matches
        from scripts import check_meep_cuda_slab as study

        plan = json.loads(study.PLAN.read_bytes())
        path = study.PLAN.with_name("meep-cuda-slab.json.gz")
        measured = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(measured["protocol_sha256"], study.digest(study.PLAN))
        self.assertEqual(measured["script_sha256"], study.digest(Path(study.__file__)))
        self.assertTrue(measured["passed"])
        self.assertEqual(len(measured["cases"]), 2)
        for case, changes in zip(measured["cases"], plan["cases"], strict=True):
            config = WaveguideConfig(**changes).model_dump()
            self.assertEqual(case["config"], dict(config, device="gpu"))
            cpu, gpu = case["cpu"], case["gpu"]
            self.assertTrue(native_target_matches(config, cpu))
            self.assertTrue(native_target_matches(case["config"], dict(
                gpu, device_name=case["device"], meep_backend=case["backend"])))
            self.assertEqual(gpu["versions"]["meep"], "1.37.0")
            for key in ("time_steps","time_step_fs","actual_duration_fs","frame_count",
                        "field_shape","versions","implementation_snapshot"):
                self.assertEqual(cpu[key], gpu[key])
            self.assertGreater(gpu["performance"]["cuda_event_elapsed_seconds"], 0)
            self.assertEqual(set(case["arrays"]), set(study.KEYS))
            for row in case["arrays"].values():
                self.assertTrue(row["exact"])
                self.assertEqual(row["gpu_sha256"],row["cpu_sha256"])
                self.assertEqual(row["maximum_absolute"], 0)

    @patch.dict(os.environ, {"MEEP_BACKEND": "cuda", "MEEP_GPU_DEVICE": "0"})
    @patch.object(slab, "_cuda_name", return_value="NVIDIA test")
    def test_explicit_selection_and_legacy_guard(self, name):
        mp = NS(fields=NS(), count_processors=lambda: 1, is_single_precision=lambda: False)
        for target in ("gpu", "cpu"):
            with self.assertRaises(RuntimeError):
                slab._selection(mp, target)
        mp.fields.backend_name = lambda: "cpu"
        self.assertEqual(slab._selection(mp, "cpu"), ({"backend":"cpu"}, "CPU"))
        name.assert_not_called()
        self.assertEqual(slab._selection(mp, "gpu"),
                         ({"backend":"cuda", "allow_cpu_fallback":False}, "NVIDIA test"))
        with patch.dict(os.environ, {"MEEP_GPU_DEVICE": "2"}), self.assertRaises(ValueError):
            slab._selection(mp, "gpu")
        for key, value in (("is_single_precision", True), ("count_processors", 2)):
            with patch.object(mp, key, return_value=value), self.assertRaises(RuntimeError):
                slab._selection(mp, "gpu")
        name.assert_called_once_with()

    def test_all_steps_and_no_fallback(self):
        valid = dict(backend_steps=90, fallback_steps=0, uploads=2, downloads=3)
        f = NS(backend_name=lambda:"cuda", allow_cpu_fallback=False, backend_stats=NS(**valid))
        sim = NS(fields=f, timestep=lambda:90)
        self.assertEqual(slab._receipt(sim, True)["backend_steps"], 90)
        with self.assertRaises(RuntimeError):
            slab._receipt(sim, False)
        for key, value in (("backend_steps", 89), ("backend_steps", 91), ("backend_steps", 0),
                           ("backend_steps", 90.), ("fallback_steps", 1), ("uploads", -1)):
            with patch.object(f.backend_stats, key, value), self.assertRaises(RuntimeError):
                slab._receipt(sim, True)
        for key, value in (("backend_name", lambda:"cpu"), ("backend_name", lambda:"mock"),
                           ("allow_cpu_fallback", True)):
            with patch.object(f, key, value), self.assertRaises(RuntimeError):
                slab._receipt(sim, True)

    def test_probe_never_retries_on_cpu(self):
        with patch.object(slab, "_solve", side_effect=RuntimeError("no CUDA")) as run:
            with self.assertRaisesRegex(RuntimeError, "no CUDA"):
                probe("meep", "gpu")
            run.assert_called_once()
            config, directory = run.call_args.args
            self.assertEqual((config["device"], config["schema_version"], directory), ("gpu", 1, None))

    def test_other_models_rejected_before_solver_import(self):
        for version in (None, 2, 3, 4, 6):
            with self.assertRaises(ValueError):
                slab.run(dict(solver="meep", device="gpu", schema_version=version), "/unused")

    @patch("backend.solver_environment.native_gpu_lock")
    @patch.object(slab, "_evolve")
    def test_probe_and_run_lock_before_solver_import(self, evolve, lock):
        lock.return_value.__enter__.side_effect = RuntimeError("occupied")
        config = dict(schema_version=1, solver="meep", device="gpu")
        with self.assertRaisesRegex(RuntimeError, "occupied"):
            probe("meep", "gpu")
        with self.assertRaisesRegex(RuntimeError, "occupied"):
            slab.run(config, "/unused")
        slab.run(dict(config, device="cpu"), "/unused")
        evolve.assert_called_once()
        self.assertEqual(lock.call_count, 2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux interprocess lock")
    def test_shared_lock_stops_gpu_before_import_and_leaves_cpu_usable(self):
        from backend import worker
        from backend.ports_probe import probe_ports
        from backend.solver_environment import native_gpu_lock
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"PHOTONICS_GPU_LOCK":tmp+"/gpu.lock"}):
            config = Path(tmp)/"config.json"
            config.write_text('{"solver":"fdtdx","device":"gpu"}')
            with patch.object(sys, "argv", ["worker", str(config), tmp]), patch.object(worker, "_dispatch") as dispatch:
                with native_gpu_lock():
                    with self.assertRaisesRegex(RuntimeError, "GPU is busy"):
                        worker.main()
                    with self.assertRaisesRegex(RuntimeError, "GPU is busy"):
                        probe_ports("fdtdx", "gpu")
                    with self.assertRaisesRegex(RuntimeError, "GPU is busy"):
                        probe("meep", "gpu")
                    dispatch.assert_not_called()
                    config.write_text('{"solver":"fdtdx","device":"cpu"}')
                    worker.main()
                    dispatch.assert_called_once()
                config.write_text('{"solver":"fdtdx","device":"gpu"}')
                worker.main()
                self.assertEqual(dispatch.call_count, 2)

    def test_all_slab_exports_include_signed_zero(self):
        import numpy as np
        from scripts.check_meep_cuda_slab import compare, KEYS
        values = {key:np.array([1.,0.]) for key in KEYS}
        other = dict(values,frames=np.array([1.,-0.]))
        checks = compare(values,other)
        self.assertFalse(checks["frames"]["exact"])
        self.assertTrue(checks["field"]["exact"])
        with self.assertRaises(ValueError):
            compare(values,dict(values,field=np.zeros(2)))
        with self.assertRaises(ValueError):
            compare(values,dict(values,epsilon=np.array([1.,np.nan])))

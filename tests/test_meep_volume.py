"""Control-plane tests. The registered native observations are checked separately."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from backend.capabilities import _probe, volume_target
from backend.study3d import example3d
from backend.study_queue import verify_target
from scripts.check_meep_volume import inspect


class VolumeControls(TestCase):
    def test_archived_measurements_match_registration_and_all_six_exports(self):
        import gzip
        from pathlib import Path
        from backend.solver_environment import native_target_matches
        from scripts import check_meep_volume as study, review_meep_volume as review
        receipt = study.PLAN.with_name("meep-volume.json.gz")
        record = json.loads(gzip.decompress(receipt.read_bytes()))
        self.assertEqual(record["script_sha256"],review.digest(Path(study.__file__)))
        self.assertEqual(record["review_sha256"],review.digest(Path(review.__file__)))
        self.assertEqual(record["protocol_sha256"],review.digest(study.PLAN))
        self.assertEqual(record["worker_driver_sha256"],review.digest(Path(study.slab.__file__)))
        self.assertTrue(record["passed"])
        snapshots = set()
        for cfg, case in zip(json.loads(study.PLAN.read_bytes())["cases"],record["cases"],strict=True):
            self.assertEqual(case["config"],dict(example3d().model_dump(),**cfg))
            self.assertTrue(case["passed"])
            reference = case["trials"][0]
            for device, row in zip(("cpu","gpu","gpu","cpu"),case["trials"],strict=True):
                config = dict(case["config"],device=device)
                metadata = dict(row,device=device,device_name=row["device"],dimensions="3D",
                                grid_shape=row["performance"]["grid_shape"])
                if device == "gpu":
                    self.assertGreater(row["performance"]["cuda_event_elapsed_seconds"],0)
                    self.assertGreater(row["samples"],0)
                    metadata["meep_backend"] = row["backend"]
                    self.assertFalse(native_target_matches(config,dict(metadata,grid_shape=[1,2,3])))
                    # Internally consistent solver and backend counts can both
                    # be wrong for the requested duration.
                    for n in (1, row["time_steps"]-1, row["time_steps"]+1):
                        bad = dict(metadata, time_steps=n, actual_duration_fs=n*row["time_step_fs"],
                                   meep_backend=dict(row["backend"],backend_steps=n))
                        self.assertFalse(native_target_matches(config, bad))
                self.assertTrue(native_target_matches(config,metadata))
                self.assertEqual(row["versions"]["meep"],"1.37.0")
                self.assertEqual(row["time_steps"],study.parse_study(config).estimate()["estimated_steps"])
                self.assertEqual(row["arrays"],reference["arrays"])
                self.assertEqual(row["exact"],dict.fromkeys(study.KEYS,True))
                self.assertGreater(row["downstream_max_Ey"],1e-6)
                snapshots.add(row["implementation_snapshot"]["sha256"])
        self.assertEqual(len(snapshots),1)
        self.assertEqual(len(record["replay"]),2)
        for replay in record["replay"]:
            self.assertEqual(replay["actual_device"],"cuda:0")
            self.assertEqual(replay["backend"]["fallback_steps"],0)
            self.assertEqual(replay["backend"]["backend_steps"],720)
            self.assertEqual(replay["arrays_sha256"],record["cases"][-1]["trials"][0]["arrays_sha256"])

    def test_stop_threshold_uses_single_precision_but_elapsed_time_is_double(self):
        from backend.solver_environment import meep_volume_clock_matches
        dt, c = .5/12, .299792458
        # The two adjacent endpoints round in opposite directions. Place the
        # requested stop halfway between each true and rounded endpoint.
        for step in (145,146):
            exact = step*dt
            duration = (exact+float(np.float32(exact)))/(2*c)
            config = dict(resolution=12,duration_fs=duration)
            for n in (145,146,147):
                clock = dict(time_steps=n,time_step_fs=dt/c,actual_duration_fs=n*dt/c)
                self.assertEqual(meep_volume_clock_matches(config,clock),n==146)

    def test_slab_probe_cannot_authorise_partial_or_fallback_volume(self):
        base = dict(available=True, version="1.37.0", actual_device="cuda:0", actual_platform="gpu",
                    device_name="NVIDIA fixture", field_max_abs=1., time_steps=144,
                    meep_backend=dict(name="cuda",backend_steps=144,fallback_steps=0,uploads=1,downloads=1,
                                      processes=1,precision="double",allow_cpu_fallback=False))
        dt = .5/12/.299792458
        valid = dict(base, grid_shape=[72,36,36], dimensions="3D", versions=dict(meep="1.37.0"),
                     time_step_fs=dt,actual_duration_fs=144*dt)
        job = dict(example3d().model_dump(), device="gpu")
        for volume in (None, dict(valid,available=False), dict(valid,grid_shape=[72,36]),
                       dict(valid,time_steps=145), dict(valid,field_max_abs=0),
                       dict(valid,time_steps=1,actual_duration_fs=dt,
                            meep_backend=dict(base["meep_backend"],backend_steps=1)),
                       dict(valid,time_step_fs=None), dict(valid,time_step_fs=dt*2),
                       dict(valid,actual_duration_fs=20.), dict(valid,actual_duration_fs=float("nan")),
                       dict(valid,meep_backend=dict(base["meep_backend"],fallback_steps=1)),
                       dict(valid,versions=dict(meep="old")), valid):
            result = SimpleNamespace(returncode=0, stdout="PROBE_JSON="+json.dumps(dict(base,volume=volume)))
            with self.subTest(volume=volume), patch("backend.capabilities.interpreter",return_value="/unused"), \
                    patch("backend.capabilities.subprocess.run",return_value=result):
                row = _probe(("meep","gpu"))
                self.assertTrue(row["available"])
                self.assertEqual(volume_target(row)["available"],volume is valid)
                with patch("backend.capabilities.capabilities",return_value=dict(targets=[row])):
                    if volume is valid:
                        verify_target(job)
                    else:
                        with self.assertRaises(ValueError):
                            verify_target(job)

    def test_bytes_shape_and_downstream_sample(self):
        ones = np.ones((2,3,4),dtype="<f4")
        a = dict(field=ones,fields=np.stack([ones]*3),epsilon=ones,x_um=np.arange(-2,2),
                 y_um=np.arange(3),z_um=np.arange(2))
        grid = [4,3,2]
        self.assertEqual(inspect(a,grid)[1],1)
        for b in (dict(a,fields=a["fields"][1:]), dict(a,x_um=-a["x_um"]),
                  dict(a,epsilon=ones*np.inf),dict(a,field=ones*2)):
            with self.assertRaises(ValueError):
                inspect(b,grid)
        ones[:,:,-1]=0.
        a["fields"][1]=ones
        with self.assertRaisesRegex(ValueError,"downstream"):
            inspect(a,grid)
        a["fields"][1,0,0,-1]=-0.
        with self.assertRaisesRegex(ValueError,"Ey"):
            inspect(a,grid)

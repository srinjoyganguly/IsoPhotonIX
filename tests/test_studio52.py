"""Admission and replay controls for the single 1,872-step study."""
import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backend import guide_mesh, solver_environment as env, study_queue as q, volume
from backend.adapters import meep3d_adapter
from backend.project import normalize_project
from backend.study3d import Waveguide3DConfig, example3d


def preset():
    return dict(example3d().model_dump(), device="gpu", resolution=52, duration_fs=18/.299792458)


class FineGrid(unittest.TestCase):
    def test_immutable_project_and_clock(self):
        c = preset()
        p = normalize_project(c)
        study = normalize_project(json.loads(p.model_dump_json())).compile("guide-1")
        self.assertEqual(study.model_dump(),c)
        plan = study.estimate()
        self.assertEqual(plan["grid"],[416,208,208])
        self.assertEqual(plan["cells"],plan["cell_limit"])
        self.assertEqual(plan["cell_limit"],17_997_824)
        self.assertEqual(plan["estimated_steps"],1872)
        self.assertEqual(plan["update_limit"],33_691_926_528)
        self.assertEqual(env.meep_volume_steps(52,60.),1871)
        self.assertEqual((env.CUDA_CELLS,env.CUDA_STEPS,env.CUDA_AXES),(4194304,1152,(256,160,160)))

    def test_do_not_generalise(self):
        c = preset()
        variants = [dict(c,**d) for d in (dict(duration_fs=60.), dict(duration_fs=60.041537),
            dict(duration_fs=math.nextafter(c["duration_fs"],math.inf)), dict(solver="fdtdx"),
            dict(device="cpu"),dict(wavelength_um=1.549),dict(pml_um=.8),dict(cladding_index=1.01),
            dict(sheet_mode_count=2),dict(sheet_modal_x_um=[2.]),dict(sheet_window_cycles=8))]
        variants.extend(dict(c,resolution=r) for r in range(33,54) if r!=52)
        for width in (4.00001,4.5):
            other = copy.deepcopy(c)
            other["geometry"]["domain"]["y"] = width
            other["geometry"]["objects"][0]["size"]["y"] = width
            variants.append(other)
        for i in range(2):
            for key in ("size","position","refractive_index"):
                other = copy.deepcopy(c)
                obj = other["geometry"]["objects"][i]
                if key=="refractive_index":
                    obj[key] += .0001
                else:
                    obj[key]["y"] += .0001
                variants.append(other)
        for i,config in enumerate(variants):
            for fn in (Waveguide3DConfig.model_validate,env.planned_grid):
                with self.subTest(case=i,entry=fn), self.assertRaises(ValueError):
                    fn(config)
        with patch.object(env,"native_gpu_lock",side_effect=AssertionError("too late")):
            for reserved in (None,env.BUFFER_GUIDES[40],env.DENSE_GUIDES[40]):
                with env.guide_reservation(reserved), self.assertRaisesRegex(ValueError,"study worker"):
                    meep3d_adapter.run(c,None)

    def test_device_plan_has_no_cross_study_override(self):
        c = preset()
        plan = Waveguide3DConfig.model_validate(c).estimate()
        resources = q.planned_resources(c,plan)
        self.assertEqual((resources["planning_host_mib"],resources["planning_gpu_mib"]),(17832,9216))
        for config,estimate in ((c,dict(plan,planning_device_mib=1)),(dict(c,resolution=40,duration_fs=60),plan),
                                (c,dict(plan,grid=[320,160,160])),(c,dict(plan,cells=1))):
            with self.assertRaises(ValueError):
                q.planned_resources(config,estimate)

    def test_three_reserves_in_queue_and_under_lock(self):
        c = preset()
        plan = Waveguide3DConfig.model_validate(c).estimate()
        job = q.planned_resources(c,plan)
        free = dict(host=22290,gpu=11520,disk=4096)
        self.assertEqual(q.admission_thresholds(c,plan),free)
        def native(host,gpu,disk):
            with patch('subprocess.check_output',return_value=f"16384,{gpu}"), \
                 patch.object(env,'available_host_bytes',return_value=host*2**20), \
                 patch('shutil.disk_usage',return_value=SimpleNamespace(free=disk*2**20)):
                return env.check_cuda_capacity(".")
        capacity = {k+"_free_mib":v for k,v in free.items()}
        capacity.update({k+"_total_mib":v*2 for k,v in free.items()})
        with env.guide_reservation(env.FINE_GRID):
            self.assertEqual(env.extended_grid(c),env.FINE_GRID)
            self.assertEqual(native(**free),plan["minimum_free_mib"])
            self.assertIsNone(q.resource_state(job,capacity,"gpu"))
            for k,n in free.items():
                with self.assertRaises(RuntimeError):
                    native(**{**free,k:n-1})
                self.assertIn("Waiting",q.resource_state(job,{**capacity,k+"_free_mib":n-1},"gpu"))
                with self.assertRaises(ValueError):
                    q.resource_state(job,{**capacity,k+"_total_mib":n-1},"gpu")
        self.assertEqual(native(**free)["device"],11520)
        with self.assertRaises(ValueError):
            env.extended_grid(c)

    def test_volume_cache_preserves_bit_pattern(self):
        with tempfile.TemporaryDirectory() as tmp:
            for same in (True,False):
                path = Path(tmp)/f"{same}.npz"
                e = np.ones((3,2,3,4),np.float32)
                e[1,0,0,0] = -0.
                f = e[1].copy()
                if not same:
                    f[0,0,0] = 0.
                np.savez(path,fields=e,field=f,epsilon=np.ones_like(f),
                         **{k+"_um":np.arange(n) for k,n in zip("xyz",(4,3,2))})
                result = volume._stored_volume(str(path),0,0,False,(4,3,2))
                self.assertFalse(result["field"].flags.writeable)
                self.assertEqual(result["field"].tobytes(),f.tobytes())
                self.assertEqual(np.shares_memory(result["field"],result["fields"]),same)
        volume._stored_volume.cache_clear()

    def test_only_the_measured_same_clock_can_bridge_requests(self):
        a,b = (dict(config=dict(resolution=r),id=str(r)) for r in [40,52])
        def compare(duration=60.,steps=1440,version=1):
            pairs = [(dict(duration_fs=duration,version=version),
                      dict(resolution=40,steps=steps,actual_fs=env.FINE_DURATION_FS)),
                     (dict(duration_fs=env.FINE_DURATION_FS,version=1),
                      dict(resolution=52,steps=1872,actual_fs=env.FINE_DURATION_FS))]
            with patch.object(guide_mesh,"measured",side_effect=pairs), \
                 patch.object(guide_mesh,"read_trace",return_value=(dict(ey=[1.,2.]),[])):
                return guide_mesh.mesh_comparison(a,b,Path("."))
        self.assertEqual(compare()["metrics"]["relative_l2"],0.)
        for changed in (dict(duration=59.99),dict(steps=1439),dict(version=2)):
            with self.assertRaises(ValueError):
                compare(**changed)

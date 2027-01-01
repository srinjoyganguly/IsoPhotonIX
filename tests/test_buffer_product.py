"""A measured larger volume must not extend the editable grid limit."""
import copy
import gzip
import json
import unittest

import numpy as np

from backend import solver_environment as env, study_queue, volume
from backend.project import normalize_project
from backend.study3d import Waveguide3DConfig
from scripts import review_buffer_product as p


class Clearance(unittest.TestCase):
    def test_two_exact_templates_and_resource_stops(self):
        for r, grid, limits in ((36,[288,162,144],(8522,9482,1024)),
                                (40,[320,180,160],(11570,12530,1250))):
            cfg=p.old.guide(p.w.inputs()[r])
            obj=normalize_project(cfg)
            study=normalize_project(json.loads(obj.model_dump_json())).compile("guide-1")
            self.assertEqual(cfg,study.model_dump())
            plan=study.estimate()
            self.assertEqual((plan["grid"],plan["cells"],plan["cell_limit"]),(grid,144*r**3,144*r**3))
            self.assertEqual(plan["estimated_steps"],36*r)
            self.assertEqual(plan["update_limit"],36*r*plan["cells"])
            free=dict(zip(("host","gpu","disk"),limits))
            self.assertEqual(study_queue.admission_thresholds(cfg,plan),free)
            expected=dict(host=limits[0],device=limits[1],disk=limits[2])
            self.assertEqual(plan["minimum_free_mib"],expected)
            job=study_queue.planned_resources(cfg,plan)
            available={k+"_free_mib":n for k,n in free.items()}
            available.update({k+"_total_mib":16384 for k in free})
            self.assertIsNone(study_queue.resource_state(job,available,"gpu"))
            for k,n in free.items():
                short={**available,k+"_free_mib":n-1}
                self.assertIn("Waiting",study_queue.resource_state(job,short,"gpu"))
            for change in (dict(resolution=32),dict(resolution=44),dict(duration_fs=59.99),
                           dict(pml_um=.8),dict(wavelength_um=1.56),dict(device="cpu"),dict(solver="fdtdx")):
                with self.assertRaises(ValueError):
                    Waveguide3DConfig.model_validate({**cfg,**change})
            for width,base in ((4,4.5),(4.5,4),(4.50001,4.50001),(5,5)):
                other=copy.deepcopy(cfg)
                geom=other["geometry"]
                geom["domain"]["y"]=width
                geom["objects"][0]["size"]["y"]=base
                with self.assertRaisesRegex(ValueError,"Above 32"):
                    env.extended_grid(other)
            shape=tuple(grid[::-1])
            eye=np.broadcast_to(np.float32(1),shape)
            arr=dict(field=eye,epsilon=eye,fields=np.broadcast_to(eye,(3,*shape)),
                     **{a+"_um":(np.arange(n)+.5-n/2)/r for a,n in zip("xyz",grid)})
            self.assertEqual(volume.validate_volume(arr,config=cfg)["fields"].shape,(3,*shape))
            with self.assertRaisesRegex(ValueError,"centred"):
                volume.validate_volume(dict(arr,y_um=arr["y_um"]+1e-6),config=cfg)
            with self.assertRaisesRegex(ValueError,"float32"):
                volume.validate_volume(dict(arr,epsilon=np.broadcast_to(1.,shape)),config=cfg)
        self.assertEqual((env.CUDA_CELLS,env.CUDA_STEPS,env.CUDA_AXES),(4194304,1152,(256,160,160)))

    def test_worker_guard_rechecks_each_limit_and_resets(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        for grid in (*env.BUFFER_GUIDES.values(), *env.DENSE_GUIDES.values()):
            enough=env.launch_free_mib(grid)
            def check(host,device,disk):
                with patch('subprocess.check_output',return_value=f"16384,{device}"), \
                     patch.object(env,'available_host_bytes',return_value=host*2**20), \
                     patch('shutil.disk_usage',return_value=SimpleNamespace(free=disk*2**20)):
                    return env.check_cuda_capacity(".")
            self.assertEqual(check(**env.CUDA_FREE_MIB),env.CUDA_FREE_MIB)
            with env.guide_reservation(grid):
                self.assertEqual(check(**enough),enough)
                for k,n in enough.items():
                    with self.assertRaisesRegex(RuntimeError,"requires free MiB"):
                        check(**{**enough,k:n-1})
            self.assertEqual(check(**env.CUDA_FREE_MIB),env.CUDA_FREE_MIB)

    def test_buffer_record_needs_its_own_event_and_geometry(self):
        for r,grid in env.BUFFER_GUIDES.items():
            t=dict(device="cuda:0",device_kind="NVIDIA test",platform="gpu",grid_shape=list(grid),
                   cells=int(np.prod(grid)),steps=36*r,step_batches=1,spacing_um=1/r,pml_cells=.75*r,
                   synchronized_step_seconds=10.,cuda_event_elapsed_seconds=10.,acquisition_id="example",
                   dt_seconds=.5/r/.299792458*1e-15,simulated_time_fs=18/.299792458)
            meta=dict(grid_spacing_um=1/r,field_component="Ey",field_components=["Ex","Ey","Ez"],
                      device_name=t["device_kind"],performance=t)
            self.assertTrue(env._buffer_guide_record(meta,r,grid))
            for k in t:
                self.assertFalse(env._buffer_guide_record(dict(meta,performance={**t,k:None}),r,grid))
            self.assertFalse(env._buffer_guide_record(dict(meta,grid_spacing_um=.1),r,grid))
            self.assertFalse(env._buffer_guide_record(meta,r,env.DENSE_GUIDES[r]))

    def test_admission_precedes_adapter_allocation(self):
        from backend.adapters import meep3d_adapter as adapter
        from unittest.mock import patch
        for r,grid in env.BUFFER_GUIDES.items():
            cfg=p.old.guide(p.w.inputs()[r])
            self.assertEqual(env.planned_grid(cfg),grid)
            with patch.object(env,"native_gpu_lock",side_effect=AssertionError("too late")):
                for other in (None,env.DENSE_GUIDES[r],env.BUFFER_GUIDES[76-r]):
                    with env.guide_reservation(other), self.assertRaisesRegex(ValueError,"study worker"):
                        adapter.run(cfg,None)
                with env.guide_reservation(grid):
                    self.assertEqual(env.extended_grid(cfg),grid)
                for width in (4,4.5):
                    for resolution in (44,48):
                        cfg["resolution"]=resolution
                        cfg["geometry"]["domain"]["y"]=width
                        cfg["geometry"]["objects"][0]["size"]["y"]=width
                        for run in (Waveguide3DConfig.model_validate,env.planned_grid,
                                    lambda c: adapter.run(c,None)):
                            with self.subTest(width=width,r=resolution),self.assertRaises(ValueError):
                                run(cfg)

    def test_all_nine_acquisitions_and_qualified_profiles(self):
        source=p.BASE
        direct,app=[json.loads(gzip.decompress(path.read_bytes())) for path in
                    (source,source.with_name("meep-buffer-product.json.gz"))]
        self.assertEqual(app["script"],p.sha(p.Path(p.__file__)))
        self.assertEqual(app["prior"],p.sha(source))
        self.assertEqual((direct["plan"],direct["cuda_parity"],direct["mesh_pass"]),(p.w.SHA,True,True))
        lines=[v for pair in direct["metrics"].values() for v in pair.values()]
        self.assertEqual(len(lines),24)
        self.assertTrue(all(v["passed"] and max(v["trace"],v["mean_square"])<=.05 for v in lines))
        ids=set()
        self.assertEqual([c["case"]["resolution"] for c in app["cases"]],[36,40])
        for c in app["cases"]:
            r=c["case"]["resolution"]
            baseline=direct["cases"][str(r)]
            p.d.compare(baseline["cpu"],baseline["gpu"])
            ids.add(p.native.clock(baseline["gpu"],r))
            self.assertEqual(len(c["trials"]),2)
            for t in c["trials"]:
                self.assertTrue(t["passed"] and 0<t["wall_s"]<300 and 0<t["board_delta_mib"]<4096)
                self.assertTrue(0<t["child_high_water_kib"]<4096*1024)
                self.assertEqual(t["exact"],dict.fromkeys(p.m.KEYS,True))
                self.assertEqual(t["required"],p.capacity(p.old.guide(c["case"]),t["free"]))
                self.assertEqual(t["backend"],baseline["gpu"]["backend"])
                ids.add(t["performance"]["acquisition_id"])
        ui=app["installed"]
        self.assertEqual(ui["browser"],p.sha(p.BROWSER))
        self.assertEqual(set(ui["cuts"]),{"xy","xz","yz"})
        self.assertEqual([len(ui[k]) for k in ("runs","resources","checks")],[4,3,2])
        self.assertEqual(ui["config"],p.old.guide(p.w.inputs()[40]))
        self.assertEqual(ui["runs"][0]["arrays"],ui["runs"][1]["arrays"])
        for t in ui["resources"]:
            self.assertTrue(t["status"]==0 and 0<t["wall_s"]<300 and 0<t["board_delta_mib"]<4096)
        for row in ui["runs"]:
            self.assertEqual(row["backend"],direct["cases"]["40"]["gpu"]["backend"])
            self.assertEqual(row["required"],p.capacity(ui["config"],row["free"]))
            ids.add(row["performance"]["acquisition_id"])
        self.assertEqual(len(ids),9)

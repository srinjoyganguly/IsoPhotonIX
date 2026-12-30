"""Fixed-grid qualification does not increase the general 3D allocation limits."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from backend import solver_environment as env, study_queue, volume
from backend.project import normalize_project
from backend.study3d import Waveguide3DConfig
from scripts import check_large_guides, dense_guide


class DenseAdmission(unittest.TestCase):
    def test_frozen_standalone(self):
        root = Path(__file__).resolve().parents[1]
        receipt = (root/"docs/verification/meep-dense-standalone.json.gz").read_bytes()
        self.assertEqual(hashlib.sha256(receipt).hexdigest(),
                         "95b0a0e94792a51ac184518ee4ac7dd2f2b5ed8cb35117dd48db7cb738468f11")
        result = json.loads(gzip.decompress(receipt))
        self.assertEqual(result["protocol"], dense_guide.digest(dense_guide.PLAN))
        self.assertEqual(len(result["cases"]), 2)
        for row in result["cases"]:
            dense_guide.compare(row["record"],row["gpu"])
            self.assertEqual(row["gpu"]["steps"], row["case"]["steps"])
            values = row["gpu"]["arrays"]
            self.assertEqual(set(values), {"Ex","Ey","Ez","Hx","Hy","Hz","Dielectric","x","y","z","downstream"})
            self.assertGreater(values["downstream"], 1e-6)
        self.assertTrue(all(v["passed"] for v in result["mesh"].values()))

    def test_exact_guides_and_queue_headroom(self):
        for r, cells, steps, needed in ((36,5971968,1296,(8192,8570,1024)),
                                        (40,8192000,1440,(10320,11280,1112))):
            config = check_large_guides.guide(dense_guide.CASES[r])
            project = normalize_project(config)
            study = normalize_project(json.loads(project.model_dump_json())).compile("guide-1")
            self.assertEqual(study.model_dump(), config)
            plan = study.estimate()
            self.assertEqual(plan["grid"], [8*r,4*r,4*r])
            self.assertEqual(plan["cells"], cells)
            self.assertEqual(plan["estimated_steps"], steps)
            self.assertEqual(plan["cell_limit"], cells)
            self.assertEqual(plan["update_limit"], cells*steps)
            record = study_queue.make_record(json.dumps(config).encode(),b"",plan,"normal",[],1)
            req = record["resources"]
            free = dict(zip(("host_free_mib","gpu_free_mib","disk_free_mib"),needed))
            stats = {k.replace("_free_", "_total_"):16384 for k in free}
            stats.update(free)
            self.assertEqual(study_queue.admission_thresholds(config,plan),
                             dict(zip(("host","gpu","disk"),needed)))
            self.assertIsNone(study_queue.resource_state(req,stats,"gpu"))
            for key,v in free.items():
                self.assertIn("Waiting",study_queue.resource_state(req,{**stats,key:v-1},"gpu"))

    def test_no_transfer_to_editable_jobs(self):
        from backend import worker
        from backend.adapters import meep3d_adapter
        for r in (36,40):
            config = check_large_guides.guide(dense_guide.CASES[r])
            for key, value in (("solver","fdtdx"), ("device","cpu"), ("pml_um",.8),
                               ("wavelength_um",1.51), ("cladding_index",1.15), ("duration_fs",59.9),
                               ("sheet_source",dict(x_um=-2.75)), ("sheet_probes_um",[dict(x_um=0,y_um=0,z_um=0)]),
                               *(("resolution",i) for i in (33,34,35,37,38,39,41))):
                altered = dict(config,**{key:value})
                with self.subTest(r=r,key=key,value=value):
                    with self.assertRaises(ValueError):
                        Waveguide3DConfig.model_validate(altered)
                    with self.assertRaisesRegex(ValueError, "Above 32"):
                        worker._dispatch(altered,None)
                    with self.assertRaisesRegex(ValueError, "Above 32"):
                        meep3d_adapter.run(altered,None)
            for i in range(2):
                for key in ("size","position","refractive_index","rotation_deg"):
                    altered = copy.deepcopy(config)
                    obj = altered["geometry"]["objects"][i]
                    if key in ("size","position"):
                        obj[key]["y"] += .001
                    else:
                        obj[key] += .001
                    with self.assertRaises(ValueError):
                        Waveguide3DConfig.model_validate(altered)
                    with self.assertRaisesRegex(ValueError, "Above 32"):
                        env.extended_grid(altered)
            smaller = dict(config,geometry=dict(config["geometry"], domain=dict(x=6,y=3,z=3)),duration_fs=40)
            with self.assertRaisesRegex(ValueError, "Above 32"):
                env.extended_grid(smaller)
        self.assertEqual((env.CUDA_CELLS,env.CUDA_STEPS,env.CUDA_AXES),(4194304,1152,(256,160,160)))

    def test_raw_placement_is_bound_to_the_source(self):
        from backend.adapters import fdtdx3d_adapter
        config = check_large_guides.guide(dense_guide.CASES[40])
        with self.assertRaisesRegex(ValueError, "at most 32"):
            fdtdx3d_adapter.run(dict(config,solver="fdtdx"),None)
        dt = .5/40/.299792458
        backend = dict(name="cuda",backend_steps=1440,uploads=1,downloads=1,processes=1,
                       allow_cpu_fallback=False,fallback_steps=0,precision="double")
        source = dict(component="Ey",x_um=-2.75,y_um=0.,z_um=0.,width_um=.75,height_um=.5,
                      wavelength_um=1.55,amplitude=1.,startup_periods=4,
                      temporal_profile="-cos(2*pi*t/T) * clip(t/(4*T),0,1)")
        bounds = dict(x="PML both faces",y="PML both faces",z="PML both faces",pml_um=.75)
        meta = dict(dimensions="3D",actual_device="cuda:0",device_name="NVIDIA test",
                    grid_shape=[320,160,160],field_shape=[160,160,320],courant_factor=.5,
                    time_step_fs=dt,actual_duration_fs=1440*dt,time_steps=1440,meep_backend=backend,
                    versions={"meep":"1.37.0"},source=source,free_mib=env.CUDA_FREE_MIB,boundaries=bounds)
        self.assertTrue(env.native_target_matches(config,meta))
        for key in source:
            self.assertFalse(env.native_target_matches(config,dict(meta,source={**source,key:None})))
        for key in ("versions","free_mib","time_steps","source","boundaries","field_shape"):
            self.assertFalse(env.native_target_matches(config,dict(meta,**{key:None})))
        config.pop("geometry")
        self.assertFalse(env.native_target_matches(config,meta))

    def test_dense_axis_and_dtype_are_part_of_readback(self):
        for r, grid in env.DENSE_GUIDES.items():
            config = check_large_guides.guide(dense_guide.CASES[r])
            shape = grid[::-1]
            f = np.broadcast_to(np.float32(1),shape)
            raw = dict(field=f, fields=np.broadcast_to(f,(3,*shape)),epsilon=f,
                       **{key+"_um": (np.arange(n)+.5-n/2)/r for key,n in zip("xyz",grid)})
            self.assertEqual(volume.validate_volume(raw, config=config)["field"].shape, shape)
            for key in ("x_um","y_um","z_um"):
                with self.assertRaisesRegex(ValueError,"centred"):
                    volume.validate_volume({**raw,key:raw[key]+1.e-7},config=config)
            with self.assertRaisesRegex(ValueError,"float32"):
                volume.validate_volume(dict(raw,epsilon=np.broadcast_to(1,shape)),config=config)

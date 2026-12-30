"""Manufactured fields to check the guide comparison and its refusal paths."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.compare3d import compare_runs
from backend.guide_mesh import POINTS, centreline, interpolate, measured, measures, mesh_comparison
from backend.source_snapshot import capture_implementation
from backend.study3d import example3d


class Centreline(unittest.TestCase):
    def test_interpolate_signed_multilinear_field_on_shifted_nonuniform_axes(self):
        x=np.array([-.2,.5,.9,3])
        y=np.array([-1.,-.1,.2])
        z=np.array([-.4,.6])
        w,v,u=np.meshgrid(z,y,x,indexing="ij")
        data=dict(x_um=x,y_um=y,z_um=z,field=4*u-3+v-8*w+2*u*v*w)
        np.testing.assert_allclose(centreline(data),4*POINTS-3,atol=1e-14)
        u=np.linspace(-.98,.18,101)
        np.testing.assert_allclose(interpolate(data,"y",u,.81),4*.81-3+u,atol=1e-14)
        with self.assertRaisesRegex(ValueError,"axis"):
            interpolate(data,"z",u,.81)
        with self.assertRaisesRegex(ValueError,"outside"):
            centreline(data,np.array([-1.]))

    def test_signed_difference_and_fine_norm(self):
        fine=np.array([-2.,1.,-2.])
        result=measures(-.5*fine,fine)
        self.assertAlmostEqual(result["relative_l2"],1.5)
        self.assertAlmostEqual(result["relative_mean_square"],.75)
        self.assertEqual(result["maximum_abs"],3)
        self.assertIsNone(measures(fine,np.zeros(3))["relative_l2"])
        with self.assertRaises(ValueError):
            measures(fine,np.full_like(fine,np.nan))


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.a=self.create("coarse",10)
        self.b=self.create("fine",14)

    def create(self,name,r):
        config=example3d().model_dump()
        config.update(solver="meep",device="cpu",resolution=r)
        folder=self.root/name
        folder.mkdir()
        source=capture_implementation(folder)
        dt=.5e9/(299792458*r)
        shape=[8*r,4*r,4*r]
        meta=dict(config=config,solver="meep",requested_solver="meep",device="cpu",actual_device="CPU",
                  requested_device="cpu",dimensions="3D",field_components=["Ex","Ey","Ez"],field_component="Ey",
                  source=dict(component="Ey",x_um=-2.75,wavelength_um=config["wavelength_um"]),
                  grid_spacing_um=1/r,grid_shape=shape,field_shape=shape[::-1],time_steps=36*r,time_step_fs=dt,
                  actual_duration_fs=dt*36*r,courant_factor=.5,versions={"test":1},field_sampling="fixture",
                  material_sampling="fixture",boundaries="fixture",field_units="test",array_order="zyx",
                  precision="fixture",implementation_snapshot=source)
        (folder/"config.json").write_text(json.dumps(config))
        (folder/"metadata.json").write_text(json.dumps(meta))
        x,y,z=[(np.arange(n)+.5-n/2)/r for n in shape]
        ey=np.broadcast_to(2*x-1,shape[::-1]).astype(np.float32)
        np.savez_compressed(folder/"arrays.npz",field=ey,fields=np.stack((ey,ey,-ey)),
                            epsilon=np.ones_like(ey),x_um=x,y_um=y,z_um=z)
        return dict(id=name,config=config,status="completed")

    def test_order_does_not_change_the_report_or_loosen_repeatability(self):
        raw=mesh_comparison(self.b,self.a,self.root)
        self.assertEqual(raw,mesh_comparison(self.a,self.b,self.root))
        self.assertEqual(raw["coarse"]["id"],"coarse")
        self.assertEqual(len(raw["x_um"]),101)
        cuts=raw["transverse"]
        np.testing.assert_allclose(cuts["y_um"],np.linspace(-1,1,101))
        self.assertEqual([row["x_um"] for row in cuts["profiles"]],[1.,1.5,2.])
        for row in cuts["profiles"]:
            for tag in ("coarse","fine"):
                np.testing.assert_allclose(row[tag],2*row["x_um"]-1,atol=2e-7)
        for key in ("coarse","fine"):
            np.testing.assert_allclose(raw[key]["ey"],2*POINTS-1,atol=2e-7)
        with self.assertRaisesRegex(ValueError,"resolution"):
            compare_runs(self.b,self.a,self.root)

    def test_mismatched_clocks_versions_source_or_material_are_refused(self):
        folder=self.root/self.a["id"]
        saved=json.loads((folder/"metadata.json").read_bytes())
        for k,v in (("time_steps",1),("time_step_fs",2.),("actual_duration_fs",59.),("actual_device","cuda:0"),
                    ("grid_shape",[2,3,4]),("versions",{"test":2}),("array_order","xyz"),
                    ("source",dict(saved["source"],amplitude=2))):
            with self.subTest(field=k):
                (folder/"metadata.json").write_text(json.dumps(dict(saved,**{k:v})))
                with self.assertRaises(ValueError):
                    mesh_comparison(self.a,self.b,self.root)
        changed=copy.deepcopy(self.a)
        changed["config"]["geometry"]["objects"][0]["refractive_index"]+=.04
        (folder/"config.json").write_text(json.dumps(changed["config"]))
        (folder/"metadata.json").write_text(json.dumps(dict(saved,config=changed["config"])))
        with self.assertRaisesRegex(ValueError,"geometry"):
            mesh_comparison(changed,self.b,self.root)

    def test_cuda_requires_an_entire_native_trajectory(self):
        folder=self.root/self.a["id"]
        meta=json.loads((folder/"metadata.json").read_bytes())
        self.a["config"]["device"]="gpu"
        meta.update(config=self.a["config"],device="gpu",requested_device="gpu",actual_device="cuda:0")
        (folder/"config.json").write_text(json.dumps(self.a["config"]))
        native=dict(name="cuda",precision="double",allow_cpu_fallback=False,backend_steps=360,fallback_steps=0)
        for k,v in (("name","cpu"),("precision","float"),("allow_cpu_fallback",True),
                    ("backend_steps",359),("fallback_steps",1)):
            meta["meep_backend"]=dict(native,**{k:v})
            (folder/"metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"CUDA"):
                measured(self.a,folder)

    def test_no_transverse_samples_in_absorber(self):
        for job in (self.a,self.b):
            path=self.root/job["id"]
            cfg=job["config"]
            cfg["pml_um"]=1.
            (path/"config.json").write_text(json.dumps(cfg))
            m=json.loads((path/"metadata.json").read_bytes())
            (path/"metadata.json").write_text(json.dumps(dict(m,config=cfg)))
        report=mesh_comparison(self.a,self.b,self.root)
        self.assertIsNone(report["transverse"])
        self.assertEqual(len(report["fine"]["ey"]),101)

    def test_contradictory_job_receipt_is_rejected(self):
        folder=self.root/self.a["id"]
        record=json.loads((folder/"metadata.json").read_bytes())
        job=dict(self.a,result=record)
        measured(job,folder)
        job["result"]["actual_duration_fs"]+=1.
        with self.assertRaisesRegex(ValueError,"receipt disagree"):
            measured(job,folder)

    def test_matching_corrupt_dense_receipts_cannot_validate_each_other(self):
        folder=self.root/self.a["id"]
        cfg=self.a["config"]
        cfg.update(device="gpu",resolution=36)
        (folder/"config.json").write_text(json.dumps(cfg))
        meta=json.loads((folder/"metadata.json").read_bytes())
        meta.update(config=cfg,device="gpu",actual_device="cuda:0",requested_device="gpu",
                    time_steps=1296,time_step_fs=.5e9/(36*299792458),grid_spacing_um=1/36,
                    grid_shape=[288,144,144],field_shape=[144,144,288],device_name="NVIDIA test",
                    meep_backend=dict(name="cuda",precision="double",processes=1,allow_cpu_fallback=False,
                                      backend_steps=1296,fallback_steps=0,uploads=1,downloads=1),
                    free_mib=dict(host=9000,device=9000,disk=4096),versions=dict(meep="1.37.0"),
                    boundaries=dict(x="PML both faces",y="PML both faces",z="PML both faces",pml_um=.75))
        meta["source"].update(y_um=0.,z_um=0.,width_um=.75,height_um=.5,amplitude=1.,
                              startup_periods=4,temporal_profile="-cos(2*pi*t/T) * clip(t/(4*T),0,1)")
        receipt=folder/"metadata.json"
        receipt.write_text(json.dumps(meta))
        measured(dict(self.a,result=meta),folder)
        for key,part in (("source",dict(amplitude=2)),("free_mib",dict(device=1000)),
                         ("meep_backend",dict(processes=2)),("meep_backend",dict(downloads=0)),
                         ("meep_backend",dict(uploads=2))):
            altered=copy.deepcopy(meta)
            altered[key].update(part)
            receipt.write_text(json.dumps(altered))
            with self.subTest(part=part),self.assertRaisesRegex(ValueError,"CUDA"):
                measured(dict(self.a,result=altered),folder)
        receipt.write_text(json.dumps(meta))
        bad=copy.deepcopy(meta)
        bad["meep_backend"]["fallback_steps"]=1
        with self.assertRaisesRegex(ValueError,"receipt disagree"):
            measured(dict(self.a,result=bad),folder)

    def test_no_duplicate_or_forged_implementation(self):
        with self.assertRaises(ValueError):
            mesh_comparison(self.a,self.a,self.root)
        (self.root/"fine/implementation.zip").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            mesh_comparison(self.a,self.b,self.root)

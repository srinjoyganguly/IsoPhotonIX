import copy
import json
from pathlib import Path
import subprocess
import os
import sys
import tempfile
import unittest

import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend.causal_layout import example_causal_layout,probe_arrays
from backend.layout_grid import rasterize
from backend.layout_study import example_layout,LayoutStudy
from backend.project import normalize_project
from backend.voxel_material import cuboid_ranges

ROOT=Path(__file__).resolve().parents[1]


class NativeCausalLayout(unittest.TestCase):
    def test_constructive_cuboids_recover_every_object_label_with_no_volume_overlap(self):
        cfg=example_causal_layout().model_dump()
        for grid in [rasterize(cfg,include_labels=True)[3],
                     np.random.default_rng(19).integers(0,4,size=(8,10,6),dtype=np.uint8),
                     np.zeros((3,4,5),dtype=np.uint8)]:
            out=np.zeros_like(grid)
            for label,x0,x1,y0,y1,z0,z1 in cuboid_ranges(grid):
                draw=out[x0:x1,y0:y1,z0:z1]
                self.assertFalse(np.any(draw))
                draw[:]=label
            np.testing.assert_array_equal(grid,out)
        with self.assertRaisesRegex(ValueError,'limit'):cuboid_ranges(np.asarray([[[1,2]]]),limit=1)

    def test_lorentz_epsilon_infinity_and_overlap_independent_of_preview_index(self):
        cfg=example_causal_layout().model_dump();spec,axes,eps,labels=rasterize(cfg,include_labels=True)
        self.assertTrue(np.all(eps[labels>0]==2.25));self.assertEqual(set(np.unique(labels)),{0,1,2})
        self.assertGreater(spec['native_cuboids'],1)
        self.assertLess(spec['objects'][0]['assigned_cells'],spec['objects'][0]['sampled_cells_before_overlaps'])
        self.assertNotEqual(cfg['geometry']['objects'][0]['refractive_index'],cfg['geometry']['objects'][1]['refractive_index'])

    def test_material_target_sampling_band_and_monitor_admission(self):
        native=example_causal_layout().model_dump()
        for device in ('cpu','gpu'):
            case=LayoutStudy.model_validate({**native,'solver':'fdtdx','device':device})
            self.assertGreater(case.layout()['auxiliary_poles_per_cell'],0)
        for changed,message in [({'field_probe_um':None},'probe'),
                    ({'field_probe_um':{'x':2.,'y':0.,'z':0.}},'absorbing'),({'wavelength_um':1.8},'band'),
                    ({'interface_sampling':'yee-average'},'cell-center')]:
            with self.assertRaisesRegex(ValueError,message):LayoutStudy.model_validate({**native,**changed})
        normal=example_layout().model_dump();self.assertNotIn('field_probe_um',normal)
        self.assertNotIn('native_lorentz',rasterize(normal)[0])
        self.assertEqual(normal,normalize_project(normal).compile().model_dump())
        with self.assertRaisesRegex(ValueError,'probe'):
            LayoutStudy.model_validate({**normal,'solver':'fdtdx','field_probe_um':{'x':0.,'y':0.,'z':0.}})

    def test_project_round_trip_probe_and_cli(self):
        client=TestClient(app);result=client.get('/api/materials/causal-layout/example')
        result.raise_for_status();project=result.json()
        self.assertEqual(project['schema_version'],1)
        self.assertEqual(client.post('/api/projects/field-1/config',json=project).json(),example_causal_layout().model_dump())
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/'project.json'
            cmd=[sys.executable,'-m','isophotonix','material','layout-example','-o',str(target)]
            env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
            subprocess.run(cmd,env=env,cwd=temp,check=True,capture_output=True)
            self.assertEqual(json.loads(target.read_bytes()),project)
            self.assertNotEqual(subprocess.run(cmd,env=env,cwd=temp,capture_output=True).returncode,0)

    def test_probe_reader_rejects_mismatched_physical_record(self):
        times=np.linspace(0.,10.,4);fields=np.arange(12).reshape(4,3)
        meta={'actual_duration_fs':10.,'field_probe':{'samples':4}}
        for t,e in [(times[::-1],fields),(times,fields.T),(times+2,fields),(times,fields*np.nan)]:
            with self.assertRaisesRegex(ValueError,'inconsistent'):
                probe_arrays({'probe_times_fs':t,'probe_electric':e},meta)

import copy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.app import app
from backend.project import canonical_bytes, normalize_project
from backend.study3d import Waveguide3DConfig

ROOT=Path(__file__).resolve().parents[1]


class NativeGuideProjectTests(TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'examples/finite-waveguide-3d.json').read_bytes())

    def test_each_historical_name_and_explicit_device_roundtrips_exactly(self):
        for schema in ('photonics-workbench-geometry','isophotonix-geometry'):
            for solver,device in [('meep','cpu'),('meep','gpu'),('fdtdx','cpu'),('fdtdx','gpu')]:
                with self.subTest(schema=schema,solver=solver,device=device):
                    doc=copy.deepcopy(self.source);doc.update(solver=solver,device=device);doc['geometry']['schema']=schema
                    project=normalize_project(doc)
                    self.assertEqual(project.schema_version,2)
                    self.assertEqual(canonical_bytes(project.compile('guide-1').model_dump()),canonical_bytes(Waveguide3DConfig.model_validate(doc).model_dump()))
                    self.assertEqual(normalize_project(json.loads(project.model_dump_json())).model_dump(),project.model_dump())

    def test_native_parameter_limits_apply_to_editable_project_files(self):
        for key,value in [('resolution',9), ('wavelength_um',3.01), ('pml_um',0), ('device','auto')]:
            doc=normalize_project(self.source).model_dump()
            doc['studies'][0]['settings'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                normalize_project(doc)

    def test_validate3d_plans_native_stop_and_enforces_update_cap(self):
        client = TestClient(app)
        for device in ("cpu", "gpu"):
            config = dict(self.source, solver="meep", device=device, wavelength_um=2., resolution=12)
            for duration in (20.152830486462094, 20.29181605631384):
                plan = client.post("/api/validate3d",json=dict(config,duration_fs=duration)).json()["estimate"]
                self.assertEqual(plan["estimated_steps"],146)
                self.assertEqual(plan["cell_updates"],96*48*48*146)
            # A double-precision ceiling predicts 1171 steps. Meep takes
            # 1172, crossing the existing 1.2 billion cell-update cap.
            excessive = dict(config,resolution=20,duration_fs=97.650888233036)
            reply = client.post("/api/validate3d",json=excessive)
            self.assertEqual(reply.status_code,422)
            self.assertIn("study budget",reply.text)

    def test_validate_requested_source_and_boundaries(self):
        client=TestClient(app)
        def plan(**settings):
            config=dict(self.source,solver="meep",device="cpu",duration_fs=120.)
            config.update(settings)
            reply=client.post("/api/validate3d",json=config)
            self.assertEqual(reply.status_code,200,reply.text)
            return reply.json()
        self.assertEqual(plan()["source"]["component"],"Ey")
        sheet=plan(sheet_source=dict(x_um=-1.,component="Ez",amplitude=-2.))["source"]
        self.assertEqual((sheet["component"],sheet["x_um"],sheet["amplitude"]),("Ez",-1.,-2.))
        drive=dict(kind="guided-mode",x_um=-1.5,band=1,direction=1)
        custom=plan(experiment=dict(sources=[drive],monitor_x_um=[.5],bands=[1],y_boundary="periodic"))
        self.assertEqual(custom["boundaries"],"X PML, Y PERIODIC, Z PML")
        self.assertEqual(custom["source"]["sources"][0]["band"],1)
        mode=plan(solver="fdtdx",sheet_source=dict(x_um=1.,direction="-",mode_band=2))["source"]
        self.assertEqual((mode["mode_band"],mode["direction"]),(2,"-"))
        self.assertNotIn("width_um",mode)

    def test_scene_modifications_retain_native_validation(self):
        project=normalize_project(self.source).model_dump()
        project['geometry'].update(schema_version=2,components=[],materials=[])
        guide=next(obj for obj in project['geometry']['objects'] if obj['id']=='core')
        guide['size']['y']=.9375
        self.assertEqual(normalize_project(project).compile().core.size.y,.9375)
        guide['position']['x']=.1;guide['size']['x']-=.3
        with self.assertRaisesRegex(ValueError,'centered'):
            normalize_project(project).compile()

    def test_target_probe_is_specific_and_requires_real_volume(self):
        with patch('backend.app.capabilities',return_value={'targets':[{'available':True}]}) as caps:
            client=TestClient(app)
            q=client.get('/api/guide/target?solver=meep&device=cpu')
            self.assertEqual(q.json(),{'available':True});caps.assert_called_once_with(False,target=('meep','cpu'))
            url='/api/guide/target?solver=meep&device=gpu'
            self.assertFalse(client.get(url).json()['available'])
            caps.return_value={'targets':[{'available':True,'volume':{'available':True}}]}
            self.assertTrue(client.get(url).json()['available'])
            caps.assert_called_with(False,target=('meep','gpu'))
            self.assertEqual(client.get('/api/guide/target?solver=unknown&device=cpu').status_code,422)
            self.assertEqual(caps.call_count,3)

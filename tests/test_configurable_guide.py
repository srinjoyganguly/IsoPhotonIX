"""Admission and editable-project round trips for native finite-height multimode sources."""
import copy
import unittest

from pydantic import ValidationError
from backend.project import normalize_project
from backend.study3d import Waveguide3DConfig,example3d


class GuideExperimentTest(unittest.TestCase):
    def setUp(self):
        cfg=example3d().model_dump(by_alias=True)
        cfg["geometry"]["objects"]=[p for p in cfg["geometry"]["objects"] if p["id"]=="core"]
        cfg.update(duration_fs=120.,experiment={"sources":[{"kind":"guided-mode","x_um":-1.5,"band":1,"direction":1}],
            "monitor_x_um":[-.5,.5],"bands":[1,2],"y_boundary":"periodic","z_boundary":"pml"})
        self.cfg=cfg

    def test_preserve_old_and_round_trip(self):
        old=example3d().model_dump(by_alias=True)
        self.assertNotIn("experiment",old)
        current=Waveguide3DConfig.model_validate(self.cfg).model_dump(by_alias=True)
        project=normalize_project(current)
        self.assertEqual(project.studies[0].settings.experiment.model_dump(),current["experiment"])

    def test_point_positions_survive_round_trip_and_old_studies_omit_them(self):
        base=Waveguide3DConfig.model_validate(self.cfg).model_dump(by_alias=True)
        self.assertNotIn("field_probes_um",base["experiment"])
        points=[dict(x_um=.37,y_um=.09,z_um=-.13)]
        base["experiment"]["field_probes_um"]=points
        project=normalize_project(base)
        self.assertEqual(project.studies[0].settings.experiment.model_dump()["field_probes_um"],points)
        for invalid in (points+points,[dict(x_um=.37,y_um=.09,z_um=15.)],points*5):
            base["experiment"]["field_probes_um"]=invalid
            with self.subTest(invalid=invalid),self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(base)

    def test_sheet_probes_round_trip_on_all_three_explicit_targets(self):
        points=[dict(x_um=.393,y_um=-.017,z_um=.071)]
        for solver,device in (("meep","cpu"),("fdtdx","cpu"),("fdtdx","gpu")):
            base=example3d().model_dump(by_alias=True)
            self.assertNotIn("sheet_probes_um",base)
            base.update(solver=solver,device=device,sheet_probes_um=points)
            project=normalize_project(base)
            self.assertEqual(project.studies[0].settings.model_dump()["sheet_probes_um"],points)
            for invalid in (points*2,points*5,[dict(x_um=4.,y_um=.42,z_um=0.)]):
                with self.subTest(solver=solver,device=device,points=invalid),self.assertRaises(ValidationError):
                    Waveguide3DConfig.model_validate(dict(base,sheet_probes_um=invalid))
        with self.assertRaises(ValidationError):
            Waveguide3DConfig.model_validate(dict(self.cfg,sheet_probes_um=points))

    def test_sheet_drive_roundtrip_and_native_direction(self):
        base=example3d().model_dump(by_alias=True)
        self.assertNotIn("sheet_source",base)
        drive=dict(x_um=.37,component="Ez",amplitude=-.5)
        for solver,device in (("meep","cpu"),("fdtdx","cpu"),("fdtdx","gpu")):
            source={**drive,**({"direction":"-"} if solver=="fdtdx" else {})}
            model=Waveguide3DConfig.model_validate(dict(base,solver=solver,device=device,sheet_source=source))
            settings=normalize_project(model.model_dump(by_alias=True)).studies[0].settings
            self.assertEqual(settings.sheet_source.model_dump(),source)
        for source in (dict(drive,amplitude=0.),dict(drive,x_um=3.99),dict(drive,component="Ex"),dict(drive,direction="-")):
            with self.subTest(source=source), self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(dict(base,solver="meep",device="cpu",sheet_source=source))
        with self.assertRaises(ValidationError):
            Waveguide3DConfig.model_validate(dict(self.cfg,sheet_source=drive))

    def test_complex_poynting_handedness_and_phase(self):
        import numpy as np
        from backend.adapters.guide_point_readout import complex_poynting
        fields=np.array([[0,0,2j,0,-3j,0],[0,2,0,0,0,4j],[0,0,-2j,0,-3j,0]],complex)
        np.testing.assert_array_equal(complex_poynting(fields),[[3,0,0],[-4j,0,0],[-3,0,0]])
        np.testing.assert_allclose(complex_poynting(fields*np.exp(.77j)),complex_poynting(fields),atol=1e-14)

    def test_multiplane_receivers_validate_requested_and_actual_x(self):
        base=example3d().model_dump(by_alias=True)
        self.assertNotIn("sheet_modal_x_um",base)
        config=dict(base,solver="fdtdx",device="gpu",sheet_source=dict(x_um=0.),sheet_modal_x_um=[-1.,.5])
        project=normalize_project(config)
        self.assertEqual(project.studies[0].settings.sheet_modal_x_um,[-1.,.5])
        for changes in ({"sheet_modal_x_um":[.5,.51]}, {"sheet_modal_x_um":[0.]}, {"sheet_modal_x_um":[3.99]},
                        {"sheet_modal_x_um":[-2.,-1.,.5,1.,2.]},{"solver":"meep","device":"cpu"}):
            with self.subTest(changes=changes),self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(dict(config,**changes))

    def test_two_band_project_round_trip_and_source_target(self):
        import json
        from pathlib import Path
        fixture=Path(__file__).resolve().parents[1]/"examples/finite-guide-two-band.json"
        cfg=json.loads(fixture.read_bytes())
        native=normalize_project(cfg).compile()
        self.assertEqual(native.sheet_mode_count,2)
        self.assertEqual(native.sheet_source.mode_band,2)
        self.assertEqual(native.sheet_modal_x_um,[-1.5,-.5,.5,1.5])
        self.assertIn("band 2",native.warnings()[0])
        for patch in ({"solver":"meep"},{"sheet_mode_count":3},{"sheet_modal_x_um":[]},
                      {"sheet_source":dict(cfg["sheet_source"],component="Ez")}):
            with self.subTest(patch=patch),self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(dict(cfg,**patch))
        self.assertNotIn("sheet_mode_count",example3d().model_dump(by_alias=True))

    def test_final_optical_cycle_admission_and_native_clock(self):
        from scripts.prepare_sheet_two_band import config
        from backend.adapters.fdtdx_guide_planes import final_cycle_window
        cfg=config(18,2,"+")
        dt=.1058e-15
        self.assertIsNone(final_cycle_window(cfg,1039,dt))
        late=Waveguide3DConfig.model_validate(dict(cfg,sheet_window_cycles=10)).model_dump(by_alias=True)
        window=final_cycle_window(late,1039,dt)
        self.assertEqual(window["stop_step_exclusive"],1039)
        self.assertEqual(window["samples"],1039-window["first_step"])
        self.assertAlmostEqual(window["actual_cycles"],10.,delta=.5*dt/(1.55e-6/299792458.))
        self.assertGreater(window["first_sample_fs"],4*1.55/.299792458)
        for patch in ({"sheet_window_cycles":24},{"sheet_window_cycles":0},{"sheet_modal_x_um":[],"sheet_window_cycles":3}):
            with self.subTest(patch=patch),self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(dict(cfg,**patch))

    def test_odd_mode_uses_the_positive_lobe_instead_of_its_center_node(self):
        import numpy as np
        from backend.adapters.fdtdx_ports3d_adapter import canonical_source_profile
        e=np.zeros((3,1,9,5),complex)
        e[1,0,2,2],e[1,0,6,2]=-1j,1j
        ce,ch,gauge=canonical_source_profile(e,2*e,mode_index=1)
        self.assertAlmostEqual(ce[1,0,6,2],1.)
        self.assertAlmostEqual(ce[1,0,2,2],-1.)
        np.testing.assert_allclose(ch,2*ce)

    def test_native_detector_trilinear_coordinates_reproduce_affine_vector(self):
        import numpy as np
        from backend.adapters.fdtdx_guide_probes import probe_grid
        position=[.393,-.017,.071]
        layout=dict(shape=[113,57,59],dx_um=1/14,pml_cells=10)
        _,lo,weights=probe_grid(dict(zip(("x_um","y_um","z_um"),position)),layout)
        indices=np.moveaxis(np.indices((2,2,2)),0,-1)+lo
        coordinates=(indices+np.array([0.,0.,.5])-np.array(layout["shape"])/2)*layout["dx_um"]
        recovery=np.einsum("ijk,ijkc->c",weights,2.4*coordinates-.51)
        np.testing.assert_allclose(recovery,2.4*np.asarray(position)-.51,rtol=0,atol=2e-15)
        self.assertTrue((weights>=0).all())
        self.assertAlmostEqual(float(weights.sum()),1.)

    def test_reject_invalid_physics_before_worker_start(self):
        for changes in ({"monitor_x_um":[-1.5]}, {"monitor_x_um":[.01,.02]}, {"bands":[2,1]}, {"bands":[5]},
                        {"sources":[{"kind":"electric-dipole","component":"Ez","x_um":0.,"y_um":10.,"z_um":0.}]},
                        {"sources":[{"kind":"electric-dipole","component":"Ex","band":2,"x_um":-.25}]}):
            cfg=copy.deepcopy(self.cfg)
            cfg["experiment"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(cfg)
        for changes in ({"solver":"fdtdx","device":"gpu"},{"duration_fs":30.}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                Waveguide3DConfig.model_validate(dict(self.cfg,**changes))


if __name__=="__main__":
    unittest.main()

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

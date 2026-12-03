"""Public finite-difference project creation preserves the editable physical design."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from isophotonix.diffraction import example_periodic_project, fdfd_project
from isophotonix.project import read_project, save_project


class FrequencyDomainProjectInterface(unittest.TestCase):
    def test_offline_study_and_file_round_trip(self):
        base = example_periodic_project("te")
        original = json.loads(base.model_dump_json())
        study_id = base.studies[0].id
        with TemporaryDirectory() as temporary:
            target = Path(temporary) / "design.json"
            combined = fdfd_project(base, study_id, 64, target="fdfd/cpu")
            save_project(combined, target)
            reopened = read_project(target)
            self.assertEqual(base.model_dump(), original)
            self.assertEqual(reopened.model_dump(), combined.model_dump())
            self.assertEqual(reopened.geometry, base.geometry)
            self.assertEqual(reopened.studies[:1], base.studies)
            self.assertEqual(reopened.studies[-1].settings.cells_per_period, 64)
            self.assertEqual(reopened.compile("fdfd-1").device, "cpu")
            new = fdfd_project(reopened, study_id, 96, target="fdfd/cpu")
            self.assertEqual([study.id for study in new.studies[-2:]], ["fdfd-1", "fdfd-2"])
            with self.assertRaisesRegex(ValueError, "already contains"):
                fdfd_project(reopened, study_id, 64, target="fdfd/cpu")
            with self.assertRaises(FileExistsError):
                save_project(new, target)
            self.assertEqual(read_project(target), combined)

    def test_explicit_supported_target_and_te_source(self):
        base = example_periodic_project("te")
        study_id = base.studies[0].id
        with self.assertRaises(TypeError):
            fdfd_project(base, study_id, 64)
        for target in ("fdfd/gpu", "meep/cpu", ""):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "CPU"):
                fdfd_project(base, study_id, 64, target=target)
        with self.assertRaisesRegex(ValueError, "TE periodic"):
            fdfd_project(example_periodic_project("tm"), study_id, 64, target="fdfd/cpu")
        with self.assertRaisesRegex(ValueError, "TE periodic"):
            fdfd_project(base, "missing", 64, target="fdfd/cpu")
        for cells in (31, 193, 64.5):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                fdfd_project(base, study_id, cells, target="fdfd/cpu")

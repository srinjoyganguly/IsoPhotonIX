"""Portable evidence must preserve the difference between untested and failed checks."""
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts import export_optical_checks as replay


class OpticalExport(unittest.TestCase):
    def test_offline_decisions(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            archive=root/"study.zip"
            replay.bundle(archive)
            with ZipFile(archive) as z:
                self.assertTrue(all(n==Path(n).name for n in z.namelist()))
                z.extractall(root)
            tables=replay.tables(root)
            for rows in tables.values():
                self.assertEqual(len(list(csv.DictReader(replay.render(rows).splitlines()))),len(rows))
            self.assertEqual(Counter(r["joint"] for r in tables["ring-junction"]),
                             {"fail":282,"ineligible":294})
            rail=tables["circuit-rail-offset"]
            self.assertEqual(Counter(r["stability"] for r in rail),{"fail":22,"pass":18})
            for r in tables["finite-fiber-collection"]:
                self.assertEqual(r["return_phase"]=="ineligible",r["return_phase_rad"] is None)
                self.assertEqual(r["nominal"]=="pass",abs(r["vendor_error_pp"])<=2
                                 and r["nominal"]!="ineligible")
            for name in ("silicon-reserved-input-amendment.json","ring-junction.json.gz"):
                path=root/name
                saved=path.read_bytes()
                path.write_bytes(saved+b" ")
                with self.assertRaises(ValueError):
                    replay.tables(root)
                path.write_bytes(saved)

    def test_missing_decisions_cannot_pass(self):
        with self.assertRaises(ValueError):
            replay.verdict(None,True)
        with self.assertRaises(ValueError):
            replay.verdict(True,False)

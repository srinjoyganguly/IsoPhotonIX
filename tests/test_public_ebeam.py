"""Contracts for the original public SiEPIC rule deck and its native report."""
import hashlib
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

from backend import public_mask_export, public_mask_rules as rules


ROOT = Path(__file__).resolve().parents[1]
MASK = ROOT / "examples/ebeam-public/controls.gds"


class PublicEbeamTests(unittest.TestCase):
    def test_original_deck_and_input_bounds(self):
        original = (ROOT / rules.DECK).read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(), rules.DECK_SHA256)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "changed.lydrc"
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                rules.check(MASK.read_bytes(), "GOOD", deck_path=path)
        for data in (b"<layout>", MASK.read_bytes() + bytes(rules.LIMIT)):
            with self.assertRaisesRegex(ValueError, "native GDSII or OASIS"):
                rules.check(data)
        for top in (3, "", "test\nother", "x" * 129):
            with self.assertRaisesRegex(ValueError, "top-cell"):
                rules.check(MASK.read_bytes(), top)
        with patch.dict("os.environ", {"ISOPHOTONIX_KLAYOUT": "missing-isophotonix-klayout-binary"}):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                rules.check(MASK.read_bytes(), "GOOD")

    def test_report_uses_all_native_categories_and_caps_display_only(self):
        doc = ElementTree.fromstring("<report-database><description>SiEPIC-EBeam-PDK DRC</description><top-cell>TOP</top-cell><categories/><items/></report-database>")
        for name in rules.CATEGORIES:
            entry = ElementTree.SubElement(doc.find("categories"), "category")
            ElementTree.SubElement(entry, "name").text = name
        for _ in range(252):
            entry = ElementTree.SubElement(doc.find("items"), "item")
            ElementTree.SubElement(entry, "category").text = "Si_width"
            ElementTree.SubElement(entry, "multiplicity").text = "2"
        result = rules.report_xml(ElementTree.tostring(doc))
        self.assertEqual(result["total_markers"], 504)
        self.assertEqual(len(result["markers"]), 250)
        doc.find("categories/category/name").text = "changed"
        with self.assertRaisesRegex(ValueError, "categories"):
            rules.report_xml(ElementTree.tostring(doc))

    def test_export_binds_inputs_and_license(self):
        mask = MASK.read_bytes()
        report = dict(mask_sha256=hashlib.sha256(mask).hexdigest(), deck_sha256=rules.DECK_SHA256, format="gds")
        with ZipFile(BytesIO(public_mask_export.bundle(mask, report))) as archive:
            self.assertEqual(archive.read("design.gds"), mask)
            self.assertEqual(archive.read("SiEPIC_EBeam_DRC.lydrc"), (ROOT / rules.DECK).read_bytes())
            self.assertEqual(archive.read("SIEPIC-EBEAM-MIT.txt"), (ROOT / "docs/licenses/SIEPIC-EBEAM-MIT.txt").read_bytes())
            self.assertEqual(json.loads(archive.read("reference.json")), report)
        with self.assertRaisesRegex(ValueError, "do not match"):
            public_mask_export.bundle(mask + b"x", report)

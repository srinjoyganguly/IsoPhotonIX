"""Keep scalar, operator and optical decisions separate."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest


class Rotations(unittest.TestCase):
    def test_orientation_matrix(self):
        docs = Path(__file__).resolve().parents[1]/"docs/verification"
        proof = json.loads(gzip.decompress((docs/"tir-rotation.json.gz").read_bytes()))
        self.assertEqual(proof["protocol"], hashlib.sha256((docs/"tir-rotation-protocol.json").read_bytes()).hexdigest())
        rows = proof["stages"]
        self.assertEqual(len({(r["pose"], r["mesh"], r["case"]) for r in rows}), 36)
        for row in rows:
            scalar = row["case"] == "TIR" and row["pose"][1] == "-"
            self.assertEqual(row["passed"], [True,scalar,True])
            self.assertEqual(row["passed"], [x <= 1e-8 for x in row["errors"]])
        self.assertEqual(len(proof["comparisons"]), 24)
        for row in proof["comparisons"]:
            self.assertTrue(row["optics"] and row["same"])
            self.assertEqual(row["qualified"], all(row["gates"].values()))

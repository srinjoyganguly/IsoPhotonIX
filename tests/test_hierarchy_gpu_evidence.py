"""Signed physical-port evidence and explicit replay provenance."""
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from backend.hierarchy_gpu_evidence import CAPSULE, CUT16, FLUX, FLUX_PROTOCOL, NATIVE_FILES, RESULT, verified_result


class HierarchyEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]

    def test_native_ports_source_and_checks(self):
        result=verified_result(self.root)
        self.assertEqual(len(result["samples"]),48)
        self.assertEqual(len(result["stages"]),8)
        self.assertEqual(set(result["transported_source_sha256"]),{*NATIVE_FILES,"scripts/__init__.py"})
        self.assertTrue(all(s["performance"]["synchronized_step_seconds"]>0 for s in result["stages"]))

    def test_immutable_sources_survive_future_solver_edits(self):
        with tempfile.TemporaryDirectory() as where:
            root=Path(where)
            names={CAPSULE,CUT16,FLUX[16],FLUX_PROTOCOL,RESULT,"examples/hierarchical-coupler/design.gds","examples/hierarchical-coupler/direct-em.json",
                   "docs/verification/hierarchy-fdtdx-protocol.json","backend/adapters/fdtdx3d_adapter.py"}
            for name in names:
                (root/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(self.root/name,root/name)
            (root/"backend/adapters/fdtdx3d_adapter.py").write_text("future solver revision\n")
            self.assertEqual(len(verified_result(root)["field_cuts"]["rows"]),16)
            frozen=json.loads(gzip.decompress((root/CAPSULE).read_bytes()))
            frozen["members"]["backend/adapters/fdtdx3d_adapter.py"]["text"]+="changed"
            (root/CAPSULE).write_bytes(gzip.compress(json.dumps(frozen).encode(),mtime=0))
            with self.assertRaisesRegex(ValueError,"immutable"):
                verified_result(root)

    def test_phase_and_source_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as where:
            root=Path(where)
            for name in (*NATIVE_FILES,RESULT,CUT16,CAPSULE,FLUX[16],FLUX_PROTOCOL):
                (root/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(self.root/name,root/name)
            result=json.loads((root/RESULT).read_bytes())
            weak=next(s for s in result["samples"] if not s["strong"])
            weak["reported_phase_difference_rad"]=0
            (root/RESULT).write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,"unqualified"):
                verified_result(root)
            weak["reported_phase_difference_rad"]=None
            result["transported_source_sha256"].pop("scripts/gpu_timing.py")
            (root/RESULT).write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,"manifest"):
                verified_result(root)

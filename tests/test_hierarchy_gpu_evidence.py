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

    def test_plain_and_packed_cuts_are_byte_identical_and_bound(self):
        from backend.hierarchy_gpu_evidence import CUTS, cut_bytes
        for name in CUTS:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                plain, packed = root/name, root/(name+".gz")
                plain.parent.mkdir(parents=True)
                data = cut_bytes(self.root,name)
                plain.write_bytes(data)
                self.assertEqual(cut_bytes(root,name), data)
                packed.write_bytes(gzip.compress(data))
                self.assertEqual(cut_bytes(root,name), data)
                plain.write_bytes(data[:-1])
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    cut_bytes(root,name)
                plain.unlink()
                packed.write_bytes(gzip.compress(data+b"x"))
                with self.assertRaisesRegex(ValueError, "Changed"):
                    cut_bytes(root,name)
                packed.write_bytes(gzip.compress(data)[:-2])
                with self.assertRaisesRegex(ValueError, "Invalid compressed"):
                    cut_bytes(root,name)

    def test_native_ports_source_and_checks(self):
        result=verified_result(self.root)
        self.assertEqual(len(result["samples"]),48)
        self.assertEqual(len(result["stages"]),8)
        self.assertEqual(set(result["transported_source_sha256"]),{*NATIVE_FILES,"scripts/__init__.py"})
        self.assertTrue(all(s["performance"]["synchronized_step_seconds"]>0 for s in result["stages"]))

    def test_immutable_sources_survive_future_solver_edits(self):
        with tempfile.TemporaryDirectory() as where:
            root=Path(where)
            names={CAPSULE,CUT16+".gz",FLUX[16],FLUX_PROTOCOL,RESULT+".gz","examples/hierarchical-coupler/design.gds","examples/hierarchical-coupler/direct-em.json",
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
            for name in (*NATIVE_FILES,CUT16+".gz",CAPSULE,FLUX[16],FLUX_PROTOCOL):
                (root/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(self.root/name,root/name)
            from hashlib import sha256
            from unittest.mock import patch
            from backend.hierarchy_gpu_evidence import CUTS, cut_bytes

            def reject_change(result, reason):
                data=json.dumps(result).encode()
                (root/RESULT).write_bytes(data)
                with self.assertRaisesRegex(ValueError,"Changed transverse"):
                    verified_result(root)
                # Even a re-signed record must fail the underlying physics or provenance check.
                with patch.dict(CUTS,{RESULT:(len(data),sha256(data).hexdigest())}):
                    with self.assertRaisesRegex(ValueError,reason):
                        verified_result(root)

            result=json.loads(cut_bytes(self.root,RESULT))
            weak=next(s for s in result["samples"] if not s["strong"])
            weak["reported_phase_difference_rad"]=0
            reject_change(result,"unqualified")
            weak["reported_phase_difference_rad"]=None
            result["transported_source_sha256"].pop("scripts/gpu_timing.py")
            reject_change(result,"manifest")

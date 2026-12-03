"""The local tutorial list and downloads must open through the ordinary project API."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import app, manager
from backend.help_guides import GUIDES, MAX_RESOURCE_BYTES, ROOT, guide_assets, resource_bytes


class OfflineTutorials(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_all_documents_and_starters_match_the_catalog_and_open(self):
        with patch.object(manager, "submit", side_effect=AssertionError("unexpected native job")), \
             patch("subprocess.Popen", side_effect=AssertionError("unexpected external worker")):
            response = self.client.get("/api/guides")
            self.assertEqual(response.status_code, 200)
            guides = response.json()["guides"]
            required = {"strip-modes", "gap-ports", "periodic-pair", "measured-ridge", "mask-circuit", "electrostatic", "planar-eme"}
            self.assertTrue(required <= {g["id"] for g in guides if g["project"]})
            self.assertEqual({g["id"] for g in guides}, set(GUIDES))
            self.assertEqual(set(guide_assets()), {getattr(g, k) for g in GUIDES.values() for k in ("document", "project") if getattr(g,k)})
            ids = set()
            for guide in guides:
                with self.subTest(guide=guide["id"]):
                    self.assertGreaterEqual(len(guide["steps"]), 3)
                    for key in ("method", "component", "level", "scope", "objective"):
                        self.assertTrue(guide[key])
                    for kind in ("document", "project"):
                        asset = guide[kind]
                        if asset is None:
                            self.assertEqual(kind, "project")
                            continue
                        result = self.client.get(asset["url"])
                        self.assertEqual(result.status_code, 200)
                        self.assertEqual(sha256(result.content).hexdigest(), asset["sha256"])
                        self.assertEqual(result.headers["etag"], '"' + asset["sha256"] + '"')
                        self.assertEqual(len(result.content), asset["bytes"])
                        self.assertEqual(result.content, (ROOT/getattr(GUIDES[guide["id"]],kind)).read_bytes())
                        self.assertTrue(result.headers["content-disposition"].startswith("attachment;"))
                    if guide["project"] is None:
                        continue
                    project = result.json()
                    self.assertNotIn(project["id"], ids)
                    ids.add(project["id"])
                    admission = self.client.post("/api/projects/validate",json=project)
                    self.assertEqual(admission.status_code, 200, admission.text)
                    self.assertEqual(admission.json(), project)
                    for study in project["studies"]:
                        native = self.client.post("/api/projects/"+study["id"]+"/config",json=project)
                        self.assertEqual(native.status_code, 200, native.text)
                        self.assertEqual(native.json()["study_type"], study["settings"]["study_type"])
            self.assertEqual(self.client.get("/api/guides").content, response.content)

    def test_source_attribution_and_finite_pair_are_preserved(self):
        ridge = self.client.get("/api/guides/measured-ridge/project").json()
        fit = ridge["material_library"][0]
        self.assertEqual(ridge["geometry"]["objects"][0]["material_id"],fit["material_id"])
        self.assertEqual(fit["inputs"]["table"]["temperature_K"],295)
        self.assertEqual(fit["inputs"]["table"]["source"],"https://doi.org/10.1063/1.4923379")
        pair = self.client.get("/api/guides/periodic-pair/project").json()
        self.assertEqual([s["settings"]["study_type"] for s in pair["studies"]],["periodic-te","periodic-fdfd"])
        self.assertEqual(pair["studies"][1]["settings"]["cells_per_period"],64)
        self.assertTrue(self.client.get("/api/guides/mask-circuit/project").json()["process"]["layers"])

    def test_rejects_unregistered_identifiers_and_changed_resource_paths(self):
        for url in ("/api/guides/unknown/project", "/api/guides/strip-modes/metadata",
                    "/api/guides/%2E%2E%2FREADME.md/document", "/api/guides/strip-modes/project/secret"):
            self.assertEqual(self.client.get(url).status_code,404)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            target=root/"target.md"
            target.write_text("safe")
            (root/"alias.md").symlink_to(target)
            with self.assertRaises(ValueError):
                resource_bytes("alias.md",root=root)
            with self.assertRaises(ValueError):
                resource_bytes("../outside.md",root=root)
            target.write_bytes(b"x"*(MAX_RESOURCE_BYTES+1))
            with self.assertRaises(ValueError):
                resource_bytes("target.md",root=root)
            with patch("backend.help_guides.resource_bytes",side_effect=OSError("private path")):
                for url in ("/api/guides", "/api/guides/strip-modes/document"):
                    error=self.client.get(url)
                    self.assertEqual(error.status_code,503)
                    self.assertNotIn("private path",error.text)

import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from backend.metric_grating_api import export_compact, measurements
from scripts.metric_target_resources import record


class MeasuredGratingExport(unittest.TestCase):
    def test_actual_worker_and_five_signed_samples(self):
        from hashlib import sha256
        panel=measurements()["compact"]
        self.assertEqual(len(panel["wavelength_um"]),5)
        self.assertEqual(sum(row["bitwise_equal_arrays"] for row in panel["role"].values()),29)
        bundle=zipfile.ZipFile(io.BytesIO(export_compact().body))
        self.assertEqual(bundle.testzip(),None)
        source=bundle.read("source/scripts/measure_finite_metric.py")
        for row in panel["role"].values():
            self.assertEqual(sha256(source).hexdigest(),row["worker_sha256"])
        self.assertTrue({"grating.ipynb","run.py","design.json","requirements.txt"}<=set(bundle.namelist()))

    def test_resumed_gpu_intervals_preserve_prior_peak_and_report_missing_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);stem="native"
            resume=folder/(stem+"-resume");resume.mkdir()
            (resume/"resume.json").write_text(json.dumps({"end":10,"binding":{"worker_sha256":"abc"}}))
            initial={"name":"test","used_mib":100,"free_mib":900,"total_mib":1000}
            record(folder,stem,0,True,{"initial":initial,"global_peak_mib":550,"samples":4})
            (folder/(stem+".json")).write_text(json.dumps({"executed_steps":30,"worker_sha256":"abc"}))
            record(folder,stem,20,False,{"initial":initial,"global_peak_mib":400,"samples":3})
            joined=json.loads((folder/(stem+"-telemetry.json")).read_bytes())
            self.assertEqual(joined["telemetry"]["global_peak_mib"],550)
            self.assertEqual(joined["telemetry"]["samples"],7)
            self.assertFalse(joined["all_native_steps_observed"])
            self.assertEqual(joined["missing_intervals"],[[10,20]])

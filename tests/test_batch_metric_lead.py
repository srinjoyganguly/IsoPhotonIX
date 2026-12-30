import json
from pathlib import Path
import tempfile
import unittest

from scripts.batch_metric_lead import covered


class ResourceHistory(unittest.TestCase):
    def test_closed_intervals_must_reach_the_field_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def record(start, end, paused=True):
                path=root/f"m-resource-{start}-{end}.json"
                path.write_text(json.dumps(dict(start_step=start,end_step=end,worker_sha256="w",
                                                paused=paused,telemetry=dict(samples=2))))
                return path
            self.assertEqual(0,covered(root,"m","w"))
            directory=root/"m-resume"
            directory.mkdir()
            state=directory/"resume.json"
            state.write_text(json.dumps(dict(end=14,binding=dict(worker_sha256="w"))))
            with self.assertRaisesRegex(ValueError,"Unobserved"):
                covered(root,"m","w")
            record(7,14)
            with self.assertRaisesRegex(ValueError,"interval"):
                covered(root,"m","w")
            record(0,7)
            self.assertEqual(14,covered(root,"m","w"))
            with self.assertRaisesRegex(ValueError,"interval"):
                covered(root,"m","other")
            record(2,5)
            with self.assertRaisesRegex(ValueError,"interval"):
                covered(root,"m","w")

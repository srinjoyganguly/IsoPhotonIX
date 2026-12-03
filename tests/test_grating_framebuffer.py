import tempfile
import unittest
from pathlib import Path

from scripts.observe_grating_framebuffer import native_stage, summarize


class GratingFramebufferTests(unittest.TestCase):
    def test_only_live_direct_children_of_the_selected_cuda_supervisor_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for pid, parent, geometry, mesh, stage, state in (
                (18, 1, "tidy3d", 17, "device", "S"), (19, 2, "tidy3d", 17, "reference", "S"),
                (20, 3, "lumerical", 17, "device", "S"), (21, 4, "tidy3d", 17, "reference", "Z"),
            ):
                path = root / str(pid)
                path.mkdir()
                fields = [state, str(parent), *(["0"] * 17), str(88888)]
                (path / "stat").write_text(f"{pid} (worker) " + " ".join(fields))
                cmd = ["python", "/source/scripts/calibrate_finite_grating.py", "--geometry", geometry,
                       "--resolution", str(mesh), "--device", "gpu", "--stage", stage]
                (path / "cmdline").write_bytes(("\0".join(cmd) + "\0").encode())
            self.assertEqual(native_stage(1, "tidy3d", 17, root), "device")
            self.assertEqual(native_stage(2, "tidy3d", 17, root), "reference")
            self.assertIsNone(native_stage(3, "tidy3d", 17, root))
            self.assertIsNone(native_stage(4, "tidy3d", 17, root))
            self.assertIsNone(native_stage(1, "tidy3d", 16, root))

    def test_unassigned_samples_never_count_as_a_native_stage_peak(self):
        rows = [dict(stage=stage, monotonic_s=t, used_mib=used, free_mib=16000-used, util_pct=util)
                for stage, t, used, util in (("reference", 1.5, 8100, 25), ("reference", 2.8, 8600, 75),
                                             (None, 3.2, 14000, 99))]
        view = summarize(rows)
        self.assertEqual(set(view), {"reference"})
        self.assertEqual(view["reference"]["max_used_mib"], 8600)
        self.assertEqual(view["reference"]["median_utilization_percent"], 50)

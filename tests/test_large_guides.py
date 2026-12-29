import gzip
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backend import solver_environment as env
from backend.volume import validate_volume
from scripts.check_large_guides import PLAN, guide, m, sha


class LargeGuideTests(unittest.TestCase):
    cases = json.loads(PLAN.read_bytes())["cases"]

    def test_qualification_evidence(self):
        from scripts import check_large_guides as large
        out = json.loads(gzip.decompress(PLAN.with_name("meep-large.json.gz").read_bytes()))
        self.assertEqual(out["protocol"],sha(PLAN))
        self.assertEqual(out["script"],sha(Path(large.__file__)))
        self.assertEqual(out["trial"],sha(Path(m.__file__)))
        self.assertEqual(out["worker"],sha(Path(m.slab.__file__)))
        self.assertTrue(out["passed"])
        seen = set()
        for case,row in zip(self.cases,out["cases"],strict=True):
            cpu = row["cpu"]
            self.assertEqual(cpu["driver"],sha(Path(large.ref.__file__)))
            self.assertEqual(cpu["case"],case)
            self.assertEqual(cpu["device"],"cpu")
            self.assertGreater(cpu["downstream"],1e-6)
            self.assertEqual(set(cpu["expected"]),set(m.KEYS))
            self.assertEqual(len(row["runs"]),2)
            for run in row["runs"]:
                self.assertTrue(run["passed"] and env.capacity_ok(run["free_mib"]))
                self.assertEqual(run["exact"],dict.fromkeys(m.KEYS,True))
                self.assertLess(run["child_high_water_kib"],4096*1024)
                self.assertLess(run["board_delta_mib"],4096)
                self.assertLess(run["wall_s"],300)
                self.assertEqual(run["time_steps"],case["steps"])
                seen.add(run["performance"]["acquisition_id"])
                meta = dict(run,dimensions="3D",grid_shape=run["performance"]["grid_shape"],
                            device="gpu",device_name=run["device"],time_step_fs=cpu["dt_fs"],
                            meep_backend=run["backend"])
                self.assertTrue(env.native_target_matches(guide(case),meta))
                for change in (dict(versions=None),dict(free_mib={}),
                               dict(meep_backend=dict(meta["meep_backend"],downloads=0))):
                    self.assertFalse(env.native_target_matches(guide(case),dict(meta,**change)))
        self.assertEqual(len(seen),6)

    def test_installed_studio_and_reproduction(self):
        from scripts import review_large_studio as audit
        path = PLAN.with_name("meep-large.json.gz")
        trial = json.loads(gzip.decompress(path.read_bytes()))["cases"][-1]
        record = json.loads(gzip.decompress(PLAN.with_name("meep-large-studio.json.gz").read_bytes()))
        self.assertEqual(record["script"],sha(Path(audit.__file__)))
        self.assertEqual(record["browser"],sha(Path("frontend/browser-native-guide.cjs")))
        self.assertEqual(record["trials"],sha(path))
        self.assertFalse(record["first_cpu_within_300"])
        self.assertGreater(trial["cpu"]["wall_s"],300)
        self.assertEqual(trial["cpu"]["arrays"],record["cpu_recheck"]["arrays"])
        self.assertLess(record["cpu_recheck"]["wall_s"],300)
        self.assertLess(record["wall_s"],300)
        self.assertNotEqual(record["cancelled"],record["retry"])
        self.assertEqual(len(record["runs"]),4)
        self.assertEqual(len({r["acquisition"] for r in record["runs"]}),3)
        self.assertEqual(len({r["arrays"] for r in record["runs"]}),1)
        for run in record["runs"]:
            self.assertEqual(run["backend"]["backend_steps"],1152)
            self.assertEqual(run["backend"]["fallback_steps"],0)
            self.assertTrue(env.capacity_ok(run["free"]))
        self.assertEqual(len(record["replays"]),2)

    def test_bounds_and_scope(self):
        for case in self.cases:
            config = guide(case)
            plan = m.parse_study(config).estimate()
            self.assertEqual(plan["grid"],[v*case["resolution"] for v in case["size"]])
            self.assertEqual(plan["estimated_steps"],case["steps"])
            self.assertEqual(plan["minimum_free_mib"],dict(host=8192,device=8192,disk=1024))
            for change in (dict(device="cpu"),dict(solver="fdtdx"),dict(sheet_probes_um=[
                    dict(x_um=0.,y_um=0.,z_um=0.)])):
                with self.subTest(case=case["name"],change=change),self.assertRaises(ValueError):
                    m.parse_study(dict(config,**change))
        self.assertEqual(plan["cells"],4_194_304)
        self.assertEqual(plan["cell_updates"],4_831_838_208)
        with self.assertRaisesRegex(ValueError,"1,152"):
            m.parse_study(dict(config,duration_fs=60.05))
        for dims in ([257,96,96],[180,161,96],[180,96,161],[256,128,129]):
            config["geometry"]["domain"] = {k:v/32 for k,v in zip("xyz",dims)}
            with self.assertRaisesRegex(ValueError,"4,194,304"):
                env.extended_grid(config)

    def test_queue_waits_for_capacity(self):
        from backend.study_queue import make_record,resource_state
        config = guide(self.cases[-1])
        record = make_record(json.dumps(config).encode(),b"",m.parse_study(config).estimate(),"normal",[],1)
        req = record["resources"]
        stats = {f"{k}_{phase}_mib":16384 for k in ("host","gpu","disk") for phase in ("free","total")}
        self.assertIsNone(resource_state(req,stats,"gpu"))
        self.assertIn("8192",resource_state(req,dict(stats,gpu_free_mib=8191),"gpu"))
        with self.assertRaises(ValueError):
            resource_state(req,dict(stats,host_total_mib=7000),"gpu")

    @patch("backend.study_queue._gpu_memory", return_value=("GPU-test", 16384, 16000))
    def test_ancestor_limits_distinguish_impossible_from_busy(self, _gpu):
        from tempfile import TemporaryDirectory
        from backend.study_queue import capacity, resource_state, MIB
        req = dict(planning_memory_mib=128, planning_disk_mib=32, minimum_free_mib={"host":8192})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root/"sys/fs/cgroup"
            leaf = group/"parent/worker"
            leaf.mkdir(parents=True)
            (group/"cgroup.controllers").touch()
            (root/"proc/self").mkdir(parents=True)
            (root/"proc/self/cgroup").write_text("0::/parent/worker\n")
            (root/"proc/meminfo").write_text("MemTotal: 33554432 kB\nMemAvailable: 31457280 kB\n")
            (leaf/"memory.max").write_text("max")
            parent = leaf.parent
            (parent/"memory.current").write_text(str(100*MIB))
            with patch.object(env,"Path",side_effect=lambda p: root/p.lstrip("/")):
                (parent/"memory.max").write_text(str(6144*MIB))
                self.assertEqual(capacity("cpu",tmp)["host_total_mib"],32768)
                stats = capacity("gpu",tmp)
                self.assertEqual((stats["host_total_mib"],stats["host_free_mib"]),(6144,6044))
                with self.assertRaisesRegex(ValueError,"8192"):
                    resource_state(req,stats,"gpu")
                (parent/"memory.max").write_text(str(8250*MIB))
                self.assertIn("Waiting",resource_state(req,capacity("gpu",tmp),"gpu"))
                (parent/"memory.max").write_text(str(9216*MIB))
                self.assertIsNone(resource_state(req,capacity("gpu",tmp),"gpu"))

    def test_output_bound_is_request_specific(self):
        config = guide(self.cases[-1])
        def sample(shape):
            return dict(fields=np.broadcast_to(np.float32(1),(3,*shape)),
                        field=np.broadcast_to(np.float32(1),shape),epsilon=np.broadcast_to(np.float32(1),shape),
                        **{k+"_um":np.arange(n) for k,n in zip("xyz",reversed(shape))})
        arrays = sample((128,128,256))
        validate_volume(arrays,config=config)
        with self.assertRaisesRegex(ValueError,"output limit"):
            validate_volume(arrays)
        with self.assertRaisesRegex(ValueError,"requested large grid"):
            validate_volume(sample((4,4,8)),config=config)

    @patch("shutil.disk_usage")
    @patch("backend.solver_environment.available_host_bytes")
    @patch("subprocess.check_output")
    def test_admission(self,query,host,disk):
        for row,ram,free in [("16384, 8192",8192,1024),("16384,8191",8192,1024),("16384,8192",8191,1024),
                             ("16384,8192",8192,1023),("8192,8193",8192,1024),("N/A",8192,1024),
                             ("8192,8192\n8192,8192",8192,1024)]:
            query.return_value = row
            host.return_value = ram*2**20
            disk.return_value = SimpleNamespace(free=free*2**20)
            if row=="16384, 8192":
                self.assertEqual(env.check_cuda_capacity("."),env.CUDA_FREE_MIB)
            else:
                with self.assertRaises(RuntimeError):
                    env.check_cuda_capacity(".")
        query.side_effect = subprocess.TimeoutExpired("nvidia-smi",5)
        with self.assertRaises(RuntimeError):
            env.check_cuda_capacity(".")

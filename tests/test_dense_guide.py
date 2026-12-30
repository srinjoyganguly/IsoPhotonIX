import copy
import unittest
from scripts import dense_guide as dense


class DenseGuideTests(unittest.TestCase):
    def test_clock_and_capacity(self):
        for r, n in ((36, 5971968), (40, 8192000)):
            c = dense.CASES[r]
            self.assertEqual(dense.env.meep_volume_steps(r, 60), c["steps"])
            self.assertEqual(c["steps"]*.5/r, 18)
            self.assertEqual(r**3*dense.math.prod(c["size"]), n)

    def test_strict_parity(self):
        cpu = dict(steps=1440, dt_fs=.5/40/.299792458, arrays={"Ey":"measured"})
        gpu = dict(copy.deepcopy(cpu), actual="cuda", backend=dict(backend_steps=1440,
                   name="cuda", allow_cpu_fallback=False, fallback_steps=0, downloads=1, uploads=1),
                   samples=2, wall_s=24., peak_kib=2**20, peak_board_mib=4800, baseline_mib=3000,
                   free_mib=dict(host=8192, device=8192, disk=1024),
                   timing=dict(cuda_event_elapsed_seconds=20.))
        dense.compare(cpu, gpu)
        for k, v in (("actual","cpu"), ("steps",1439), ("arrays",{}), ("samples",1),
                     ("free_mib",dict(gpu["free_mib"], device=8191)), ("baseline_mib",704),
                     ("peak_kib",4096*1024), ("wall_s",300),
                     ("backend",dict(gpu["backend"],fallback_steps=1)),
                     ("backend",dict(gpu["backend"],allow_cpu_fallback=True))):
            with self.subTest(k=k), self.assertRaises(ValueError):
                dense.compare(cpu, dict(gpu, **{k:v}))

import unittest

from scripts.fine_guide import admit, inputs, next_size


class OfflineMeep(unittest.TestCase):
    def test_frozen_clock(self):
        from backend.solver_environment import meep_volume_steps, DENSE_GUIDES
        for r,c in inputs().items():
            self.assertNotIn(r,DENSE_GUIDES)
            self.assertEqual(meep_volume_steps(r,60),c['steps']-1)
            self.assertEqual(meep_volume_steps(r,18/.299792458),c['steps'])
            self.assertEqual(c['steps']*.5/r,18.)

    def test_headroom(self):
        limits=dict(host=12288,device=10240,disk=4096)
        admit(limits)
        for k in limits:
            with self.assertRaises(ValueError):
                admit(dict(limits,**{k:limits[k]-1}))

    def test_stop_if_either_memory_forecast_is_too_high(self):
        record=dict(peak_kib=3000*1024,peak_board_mib=5000,baseline_mib=2000)
        next_size(record)
        for k,v in (('peak_kib',3200*1024),('peak_board_mib',5200),('baseline_mib',5000)):
            with self.assertRaises(ValueError):
                next_size(dict(record,**{k:v}))

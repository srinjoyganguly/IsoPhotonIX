"""A signed z-registration result must survive masked phases and a failed allocation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.review_ring_grid_z import (bounds, decomposition, inspect_log, same_archive,
                                       straight_checks, threshold, MODE_WAVELENGTH, WAVES)


class VerticalResponse(unittest.TestCase):
    def test_interval_and_reversal(self):
        score=bounds(1.1,dict(bend=[.7,1.2],straight=[.8,1.2]))
        self.assertFalse(score["bend"]["passed"])
        self.assertTrue(score["straight"]["passed"])
        self.assertFalse(score["no_motion"]["passed"])
        with self.assertRaises(ValueError):
            bounds(0,dict(bend=[.2,-.2]))
        self.assertTrue(decomposition(-5,-2.5)["partial_sensitivity"])
        self.assertFalse(decomposition(-5,-2.6)["partial_sensitivity"])
        self.assertFalse(decomposition(-5,1)["partial_sensitivity"])
        self.assertEqual(decomposition(-5,1)["D_nm"],6)

    def test_each_straight_prefix_and_crop(self):
        base=dict(beta=np.zeros((3,len(WAVES))),valid=np.ones(len(WAVES),bool))
        next_=dict(base,beta=np.full((3,len(WAVES)),.01*2*np.pi/MODE_WAVELENGTH))
        forecast=dict(lambda_um=MODE_WAVELENGTH,control={
            "1.45":dict(delta_n={"straight":.0101}),"1.65":dict(delta_n={"straight":.0099})})
        def flags():
            c=straight_checks([base,base],[next_,next_],forecast)
            return [a["passed"] for a in c.values()]
        self.assertEqual(flags(),[True,True])
        next_['beta'][0,WAVES==MODE_WAVELENGTH]+= .00045*2*np.pi/MODE_WAVELENGTH
        self.assertEqual(flags(),[False,False])

    def test_memory_gate_uses_larger_observation(self):
        cell=dict(sampled_peak_global_mib=5000,baseline_idle_used_mib=2000,
                  allocator_peak_bytes_in_use=4000*2**20,peak_delta_used_for_estimate_mib=4000,
                  physical_model=dict(shape=[1,2,3]),cells=6)
        m=dict(roles=dict(reference=cell,device=cell),candidate_cells=9,total_mib=16384)
        self.assertEqual(threshold(m),10448.)
        cell['peak_delta_used_for_estimate_mib']=3000
        with self.assertRaises(ValueError):
            threshold(m)

    def test_record_driver_failure_even_if_next_window_was_saved(self):
        with tempfile.TemporaryDirectory() as s:
            p=Path(s)
            for k in ("memory","r28-bottom-reference-t1","r28-top-reference-t1","r28-plus-half-t1"):
                log=p/(k+"-123.log")
                log.write_text("saved")
            log.write_text("Failed to allocate device memory of 4.00GiB\nsaved")
            self.assertEqual(len(inspect_log(p,28,True)[log.name]["allocation_errors"]),1)
            with self.assertRaises(ValueError):
                inspect_log(p,28,False)
            tag=log.with_suffix(".telemetry.json")
            obs=dict(fields=["wall_seconds","memory_used_MiB","memory_free_MiB","GPU_utilization_percent",
                             "board_power_W","temperature_C","SM_clock_MHz"],
                     wall_s=20,samples=[[1,4000,12000,100,100,80,1000]],returncode=0,errors=[])
            tag.write_text(json.dumps(obs))
            self.assertEqual(inspect_log(p,28,True)[log.name]["max_sample_interval"],19.)
            obs["fields"].reverse()
            tag.write_text(json.dumps(obs))
            with self.assertRaises(ValueError):
                inspect_log(p,28,True)

    def test_bitwise_includes_zero_sign(self):
        with tempfile.TemporaryDirectory() as s:
            a,b=[Path(s)/(t+".npz") for t in "ab"]
            np.savez(a,d=np.array([0.]))
            np.savez_compressed(b,d=np.array([-0.]))
            self.assertEqual(same_archive(a,b)["changed"],["d"])

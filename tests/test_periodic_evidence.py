"""Adverse controls for physical registration and qualified cross-device observables."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from periodic_receipt import VECTOR_RECEIVER, check_periodic_receiver
from qualify_periodic import compare
from qualify_periodic_targets import compare_device_arrays


class PeriodicEvidenceTests(unittest.TestCase):
    def test_shape_broadcasting_and_nonfinite_values_fail(self):
        row=dict(r_real=[1.],r_imag=[0.],t_real=[0.],t_imag=[0.],order_R=[1.],order_T=[0.])
        native={key:[value] for key,value in row.items()} | {'orders':[0]}
        self.assertEqual(compare((np.array([0]),[row]),native,.01)['r']['maximum_order_power_error'],0.)
        for key, bad in [('order_R',[1.]),('t_real',[[float('nan')]])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare((np.array([0]),[row]),{**native,key:bad},.01)

    def test_joint_nan_and_infinity_cannot_pass_a_valid_bin(self):
        for a,b in ((np.nan,np.nan),(np.inf,0.),(0.,-np.inf)):
            x={'valid_bin': np.array([True]),'r':np.array([a])}
            y={**x,'r':np.array([b])}
            with self.assertRaisesRegex(ValueError,'nonfinite'):
                compare_device_arrays(x,y)

    def test_different_digests_and_shifted_planes_rejected_before_comparison(self):
        mesh=128
        pitch=1./mesh
        fields=np.zeros((2,2,1,1)).tolist()
        stage={'dft_drift':[0.]}
        raw={'case':'test','implementation_sha256':VECTOR_RECEIVER,'protocol_sha256':'x','polarization':'TM',
             'wavelength_um':[2.],'cells_per_period':mesh,'settling_windows_um_c':[80,20],'device':'CPU',
             'meep_version':'1.35.0','grid_xy':[mesh,round(6.4/pitch)],'cells_per_um':mesh,'actual_period_um':1.,
             'orders':[0],'stages':{'reference':stage,'device':stage},'native_modal_fields':{
             k:{'real':fields,'imag':fields} for k in ('reference','device')},
             'physical_planes_um':{'source':-round(2.05/pitch)*pitch,'front':-.25,'rear':.25,
                                   'incident_monitor':-.75,'transmission_monitor':.75}}
        for key in ('r_real','r_imag','t_real','t_imag','order_R','order_T'):raw[key]=[[0.]]
        for key in ('flux_R','flux_T','reference_backward_to_forward'):raw[key]=[0.]
        def check(r):
            check_periodic_receiver(r,'x',case='test',wavelength_um=[2.],period_um=1.,thickness_um=.5,
                                    top_index=1.,polarization='TM',mesh=mesh,windows=([80,20],),implementation=VECTOR_RECEIVER)
        check(raw)
        for key, bad in [('protocol_sha256','unrelated'),('actual_period_um',1.001),('implementation_sha256','different'),
                         ('physical_planes_um',{**raw['physical_planes_um'],'front':-.24})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                check({**raw,key:bad})

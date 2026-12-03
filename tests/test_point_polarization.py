"""Coordinate convention, optical limits, weak-channel masks and standalone export validation."""
import io
import json
import unittest
import zipfile
import numpy as np
from backend.polarization import analyze_trace,C_UM_PER_FS
from backend.polarization_export import bundle


def samples(a,*,t=None,phase=.37):
    t=np.linspace(100.,180.,1601) if t is None else t
    wave=1.55
    phase_arg=2*np.pi*(t-t[0])/(wave/C_UM_PER_FS)
    e=np.real(np.outer(np.exp(-1j*(phase_arg-phase)),np.asarray(a)))
    e+=np.array([.7,-1.1,.4])
    return {'times_fs':t.tolist(),'field_components':['Ex','Ey','Ez'],'wavelength_um':wave,
            'electric':e.tolist(),'position_um':{'x':0.,'y':.5,'z':.1},'source_um':{'x':-.8,'y':0.,'z':0.}}


def analyze(trace,plane='xy',start=None,stop=None):
    return analyze_trace(trace,plane=plane,start_fs=trace['times_fs'][0] if start is None else start,
                         stop_fs=trace['times_fs'][-1] if stop is None else stop)


class PointPolarizationTests(unittest.TestCase):
    def test_linear_circular_and_signed_elliptical_harmonics(self):
        for a,s3,ratio,azimuth in [([1,0,0],0.,0.,0.),([1,1,0],0.,0.,45.),([1,1j,0],1.,1.,None),
                                   ([1,-1j,0],-1.,-1.,None),([1,.5j,0],.8,.5,0.)]:
            with self.subTest(a=a):
                r=analyze(samples(a));self.assertEqual(r['status'],'qualified')
                e=r['ellipse'];self.assertAlmostEqual(e['normalized_stokes'][2],s3,places=12)
                self.assertAlmostEqual(e['signed_minor_major'],ratio,places=12)
                self.assertAlmostEqual(e['poincare_radius'],1.,places=12)
                if azimuth is None:self.assertIsNone(e['major_axis_azimuth_deg'])
                else:self.assertAlmostEqual(e['major_axis_azimuth_deg'],azimuth,places=12)

    def test_ellipse_plane_and_time_shift_invariance_and_axes(self):
        angle=np.radians(38.)
        principal=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])@np.array([1,.28j])
        t=np.linspace(50000.,50080.,1801)
        a=[principal[0],.43,principal[1]]
        for phase in (0.,1.4,3.8):
            r=analyze(samples(a,t=t,phase=phase),'xz')
            self.assertEqual(r['normal'],'−y');self.assertAlmostEqual(r['ellipse']['signed_minor_major'],.28,places=11)
            self.assertAlmostEqual(r['ellipse']['major_axis_azimuth_deg'],38.,places=10)
        r=analyze(samples([0,1j,-.5]),'yz');self.assertEqual(r['normal'],'+x');self.assertEqual(r['axes'],['Ey','Ez'])

    def test_drift_weak_channel_nonharmonic_and_undersampled_windows(self):
        trace=samples([1,.3j,.5])
        short=analyze(trace,start=100.,stop=110.)
        self.assertIn('time_window_too_short',short['failed_gates']);self.assertIsNone(short['ellipse'])
        weak=analyze(samples([0.,0.,1.]));self.assertIn('unresolved_projected_harmonic',weak['failed_gates'])
        empty=analyze(samples([0.,0.,0.]));self.assertIsNone(empty['ellipse'])
        coarse=analyze(samples([1,.5j,0],t=np.linspace(0,120,61)))
        self.assertIn('undersampled_waveform',coarse['failed_gates'])
        f=np.array(trace['electric']);f[len(f)//2:]*=1.7;trace['electric']=f.tolist()
        self.assertIn('phasor_drift',analyze(trace)['failed_gates'])
        trace=samples([1,.3j,.5]);f=np.array(trace['electric'])
        t=np.array(trace['times_fs']);f[:,0]+=.6*np.sin(4*np.pi*t/(1.55/C_UM_PER_FS));trace['electric']=f.tolist()
        self.assertIn('nonharmonic_residual',analyze(trace)['failed_gates'])

    def test_input_bounds_and_offline_projection_bundle(self):
        trace=samples([1,.4j,0]);options=dict(plane='xy',start_fs=100.,stop_fs=180.)
        for change in ({'plane':'yx'},{'start_fs':99.9},{'stop_fs':181.},{'start_fs':True},{'stop_fs':float('nan')}):
            with self.subTest(change=change),self.assertRaises(ValueError):analyze_trace(trace,**{**options,**change})
        with self.assertRaises(ValueError):analyze({**trace,'times_fs':list(reversed(trace['times_fs']))})
        with zipfile.ZipFile(io.BytesIO(bundle(trace,**options))) as ar:
            self.assertEqual(json.loads(ar.read('reference.json')),analyze(trace));self.assertIn('replay.ipynb',ar.namelist())
            self.assertEqual(json.loads(ar.read('probe.json')),trace)

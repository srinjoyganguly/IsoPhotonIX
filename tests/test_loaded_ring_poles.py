import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
from scripts.loaded_ring_poles import (
    CHANNELS,METHODS,SPECTRAL_WAVES,candidate_clusters,common_poles,field_observations,linewidth)


class CavityPoleChecks(unittest.TestCase):
    def test_true_frequency_halfwidth_and_coarse_gauge(self):
        center=1.545;q=1050.
        amplitude=1/(1+2j*q*(center/SPECTRAL_WAVES-1))
        measured=linewidth(SPECTRAL_WAVES,abs(amplitude)**2)
        self.assertTrue(measured['eligible']);self.assertLess(abs(measured['q']/q-1),.001)
        self.assertLess(abs(measured['peak_um']-center),1e-12)

    def test_split_peaks_fail_the_single_line_interpretation(self):
        w=SPECTRAL_WAVES
        def power(l):return 1/(1+(2*1600*(l/w-1))**2)
        m=linewidth(w,power(1.545)+power(1.54615))
        self.assertFalse(m['eligible'])
        self.assertGreaterEqual(m['near_peak_local_maxima'],2)

    def test_unstable_eigenfrequency_is_rejected(self):
        base={'eligible':True,'wavelength_nm':1545.,'q':1000.}
        variants={k:[dict(base)] for k in METHODS};variants['c-nf24'][0]['wavelength_nm']+=.30
        self.assertEqual(candidate_clusters(variants),[])

    @unittest.skipUnless(importlib.util.find_spec('meep') and (Path(sys.prefix)/'lib/libharminv.so').is_file(),
                         'Requires the registered native Meep/Harminv worker')
    def test_synthetic_multichannel_pole_with_true_basis_and_cap_checks(self):
        dt=.171;times=np.arange(0,3200,dt);freq=1/1.5449;quality=1100.
        sig=np.array([np.cos(2*np.pi*freq*times+a)*np.exp(-np.pi*freq*times/quality) for a in (.1,.4,.8,1.4)]).T
        groups=field_observations(times,sig);ref_t=times[times<150];reference=np.zeros((len(ref_t),len(CHANNELS)))
        per_channel,matched=common_poles(groups,times,sig,ref_t,reference)
        self.assertTrue(all(len(v)==1 for v in per_channel.values()))
        self.assertEqual(len(matched),1);self.assertEqual(len(matched[0]['signals']),4)
        self.assertLess(abs(matched[0]['wavelength_nm']-1544.9),.002)
        self.assertLess(abs(matched[0]['q']/quality-1),.002)
        # At least one raw libharminv root is outside the physical fitting band.
        self.assertTrue(any(not row['eligible'] for d in groups.values() for rows in d.values() for row in rows))

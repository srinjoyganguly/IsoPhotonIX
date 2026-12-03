"""Stored scalar polarizations, physical interface phases, energy and dielectric masks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from backend.periodic import example_periodic
from backend.periodic_results import acquire, read_arrays, response


class PeriodicEvidence(unittest.TestCase):
    def setUp(self):
        scratch=TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.output=Path(scratch.name)
        self.case=example_periodic().model_dump()
        self.case.update(top_index=1.22,bottom_index=1.63,incidence_deg=24.,wavelength_um=[1.42],half_orders=7)
        self.case['layers'][0]['centre_fraction']=.05

    def native(self,polarization):
        case={**self.case,'study_type':'periodic-'+polarization}
        meta=acquire(case,self.output)
        (self.output/'metadata.json').write_text(json.dumps({**meta,'config':case}))
        return case,read_arrays(self.output,case)

    def test_signed_physical_field_evidence(self):
        case,original=self.native('te')
        stored=response(self.output)
        self.assertEqual(stored['field']['component'],'Ey')
        self.assertEqual(stored['field']['real'],stored['field']['electric_real'])
        self.assertEqual(stored['field']['imag'],stored['field']['electric_imag'])
        for changed in ('r','t','electric','Bloch','epsilon','power'):
            with self.subTest(changed=changed):
                a={k:v.copy() for k,v in original.items()}
                if changed=='epsilon':
                    a['epsilon'][2,11]+=.01
                elif changed=='Bloch':
                    a['electric'][1,-1]+=1j*.01
                elif changed=='power':
                    for pol in ('r','t'):
                        a[pol]*=.9
                        a['power_'+pol]*=.9**2
                else:
                    a[changed]*=np.exp(1j*.11)
                np.savez_compressed(self.output/'arrays.npz',**a)
                with self.assertRaises(ValueError):
                    read_arrays(self.output,case)

    def test_signed_tm_gauge_and_exterior_admittance(self):
        case,a=self.native('tm')
        stored=response(self.output)
        self.assertEqual(stored['field']['component'],'Hy')
        self.assertNotIn('electric_real',stored['field'])
        self.assertEqual(stored['field']['real'],stored['field']['magnetic_real'])
        self.assertEqual(stored['field']['imag'],stored['field']['magnetic_imag'])
        theta=np.deg2rad(case['incidence_deg'])
        u=case['top_index']*np.sin(theta)
        transmitted_admittance=np.sqrt(case['bottom_index']**2-u**2)/case['bottom_index']**2
        incident_admittance=np.cos(theta)/case['top_index']
        zero=case['half_orders']
        power=transmitted_admittance/incident_admittance*abs(a['t'][0,zero])**2
        self.assertAlmostEqual(power,a['power_t'][0,zero],places=12)
        a['magnetic'][:,-1]*=-1
        np.savez_compressed(self.output/'arrays.npz',**a)
        with self.assertRaises(ValueError):
            read_arrays(self.output,case)

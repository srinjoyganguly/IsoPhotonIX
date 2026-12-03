import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.strip_mode_solver import _bilinear, acquire


def configuration():
    core={'id':'strip','name':'Core','kind':'box','visible':True,'rotation_deg':0.,
          'position':{'x':0.,'y':0.,'z':0.},'size':{'x':2.,'y':.5,'z':.22},
          'refractive_index':3.475,'radius':.25,'inner_radius':0.}
    geometry={'schema':'isophotonix-geometry','schema_version':2,'name':'Strip','units':'um','mode':'draft-3d',
              'domain':{'x':3.,'y':3.,'z':3.},'materials':[],'components':[],'objects':[core]}
    return {'schema_version':17,'study_type':'strip-vector-modes','solver':'mpb','device':'cpu',
            'geometry':geometry,'core_object_id':'strip','wavelength_um':1.55,'cladding_index':1.46,
            'resolution':32,'family':'quasi-TE'}


class VectorStripTests(unittest.TestCase):
    def test_periodic_interpolation_respects_axes_and_vector_phase(self):
        array=np.zeros((3,12,8),complex)
        array[:,11,7]=[1,2j,-1j]
        pos=(3*((11.5)/12-.5),2*((7.5)/8-.5))
        expected=array[:,11,7]/4
        np.testing.assert_allclose(_bilinear(array,(3,2),pos),expected,atol=5e-15)
        np.testing.assert_allclose(_bilinear(array,(3,2),(pos[0]+3,pos[1]-2)),expected,atol=5e-15)

    def test_requested_gpu_fails_before_any_native_import(self):
        c=configuration();c['device']='gpu'
        with tempfile.TemporaryDirectory() as folder,self.assertRaisesRegex(ValueError,'CPU'):
            acquire(c,folder)

    @unittest.skipUnless(importlib.util.find_spec('meep') is not None,'Registered native Meep/MPB CPU required')
    def test_native_wavevector_fields_group_velocity_and_signed_power(self):
        with tempfile.TemporaryDirectory() as folder:
            meta=acquire(configuration(),folder);metrics=meta['metrics']
            self.assertEqual(meta['actual_device'],'CPU');self.assertTrue(metrics['qualified'])
            self.assertTrue(1.46<metrics['n_eff']<3.475)
            self.assertAlmostEqual(metrics['power_integral'],1.,places=11)
            self.assertLess(abs(metrics['native_group_velocity_over_c']-metrics['energy_velocity_over_c']),1e-7)
            with np.load(Path(folder)/'arrays.npz',allow_pickle=False) as a:
                self.assertEqual(set(a.files),{'epsilon','electric','magnetic','displacement','power_x','y_um','z_um'})
                e,h=a['electric'],a['magnetic'];np.testing.assert_allclose(a['power_x'],.5*(e[1]*h[2].conj()-e[2]*h[1].conj()).real)
                anchor=tuple(metrics['anchor_yz_index']);self.assertGreater(e[(1,*anchor)].real,0)
                self.assertLess(abs(e[(1,*anchor)].imag),1e-12)

import copy
import unittest

import numpy as np

from backend.passport import _vector_eme_record


class VectorPassportTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(mode_count=2, field_wavelength_index=0)
        # Three good incident continuity residuals and one withheld channel.
        self.gates = dict(eigen_residual=True,pml_energy=True,field_continuity=False,passive_ports=True,mode_identity=True)
        mode = dict(residual=1e-12,pml_intensity_fraction=.001)
        self.meta = dict(wavelengths=[dict(wavelength_um=1.55,gates=self.gates,pass_all=False,
                         modes=[[mode,mode],[mode,mode]],native_continuity_residuals=[[.04,.11,.02,.05]])],
                         tracking=[[]],qualified=False,field_reference="exp(i beta x - i omega t)",terminal_power="Signed axial flux")
        S = np.zeros((1,4,4),complex)
        S[0,3,1]=.1+.6j
        S[0,1,1]=-.03+.04j
        self.arrays = dict(wavelength_um=np.array([1.55]),beta=np.ones((1,2,2),complex),S=S,
                           power_rt=np.broadcast_to([.0025,.95],(1,4,2)))

    def test_physical_input_status_and_signed_phase(self):
        record=_vector_eme_record(self.config,self.meta,self.arrays)
        ports=record['wavelength_status'][0]['inputs']
        self.assertEqual([p['checks']['field_continuity'] for p in ports],[True,False,True,True])
        self.assertEqual([(p['side'],p['mode_number']) for p in ports],[('left',1),('left',2),('right',1),('right',2)])
        self.assertEqual(ports[1]['same_mode_t'],{'real':.1,'imag':.6})
        self.assertEqual(ports[1]['same_mode_r'],{'real':-.03,'imag':.04})
        self.assertEqual(record['native_arrays']['S']['shape'],[1,4,4])

    def test_changed_native_checks_cannot_promote_a_failed_channel(self):
        meta=copy.deepcopy(self.meta)
        meta['wavelengths'][0]['gates']['field_continuity']=True
        with self.assertRaisesRegex(ValueError,'gate disagrees'):_vector_eme_record(self.config,meta,self.arrays)
        meta=copy.deepcopy(self.meta)
        meta['wavelengths'][0]['native_continuity_residuals'][0][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'interface'):_vector_eme_record(self.config,meta,self.arrays)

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


class ReplayedSectionView(unittest.TestCase):
    def test_right_input_at_an_offcenter_plane_retains_native_fields_and_phase(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from backend.reproduction_runtime import vector_eme_view
        config=dict(study_type='vector-eme',mode_count=1,field_wavelength_index=0,section_object_ids=['segment'],
                    geometry={'objects':[dict(id='segment',position={'x':1.},size={'x':2.})],'domain':{'y':2.,'z':2.}})
        meta=dict(reference_planes_x_um=[0.,2.],field_reference='positive beta along +x',wavelengths=[
                    dict(gates={'field_continuity':True},native_continuity_residuals=[])])
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name,data in (('config',config),('metadata',meta)):(root/f'{name}.json').write_text(json.dumps(data))
            mode=np.ones((1,1,3,2,2),complex);forward=np.zeros((1,1,2),complex);back=forward.copy();back[0,0,1]=1
            S=np.array([[[0,.3+.4j],[.3+.4j,-.1j]]])
            np.savez(root/'arrays.npz',E=mode,H=2*mode,beta=[[[2.]]],forward_left=forward,backward_right=back,
                     S=S,wavelength_um=[1.55],power_rt=np.array([[[0,.25],[.01,.25]]]))
            view=vector_eme_view(root,section=0,channel=1,fraction=.75)
            self.assertEqual(view['x_um'],1.5)
            self.assertEqual((view['incident_side'],view['spectra'][0]['r'],view['spectra'][0]['t']),('right',-.1j,.3+.4j))
            np.testing.assert_allclose(view['E_native'][:,0,0],np.exp(1j)*np.array([-1,1,1]))
            np.testing.assert_allclose(view['H_native'][:,0,0],2*np.exp(1j)*np.array([1,-1,-1]))
            np.testing.assert_allclose(view['electric_intensity'],3)
            with self.assertRaises(ValueError):vector_eme_view(root,section=1)

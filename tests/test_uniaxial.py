"""Reciprocal lab-frame material contract, vector-only native admission and analytical optical limits."""
import copy
import hashlib
from pathlib import Path
import sys
import unittest
import numpy as np

from backend.causal_layout import example_uniaxial_layout,tensor_records
from backend.geometry_draft import validate_material,evaluate_material,uniaxial_tensor,material_reference_index
from backend.layout_study import LayoutStudy
from backend.project import normalize_project
from backend.thin_film import film_spectrum

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from polarized_slab import slab_jones,schur_indices


def crystal(**values):
    return dict({'id':'crystal','name':'Fixture','model':'uniaxial','reference_wavelength_um':1.55,
                 'source':'analytical test','notes':'','n_ordinary':1.5,'n_extraordinary':2.,'polar_deg':90.,'azimuth_deg':45.},**values)


class TensorTests(unittest.TestCase):
    def test_lab_frame_45_degrees_conjugate_rotation_and_degenerate_limits(self):
        mat=validate_material(crystal())
        expected=[[3.125,.875,0],[.875,3.125,0],[0,0,2.25]]
        np.testing.assert_allclose(uniaxial_tensor(mat),expected,atol=1e-14)
        np.testing.assert_allclose(np.linalg.eigvalsh(expected),[2.25,2.25,4.])
        np.testing.assert_allclose(uniaxial_tensor(crystal(polar_deg=90.,azimuth_deg=225.)),expected,atol=1e-14)
        neg=uniaxial_tensor(crystal(azimuth_deg=-45.))
        self.assertAlmostEqual(neg[0][1],-.875)
        np.testing.assert_allclose(uniaxial_tensor(crystal(n_extraordinary=1.5)),np.eye(3)*2.25)
        np.testing.assert_allclose(schur_indices(uniaxial_tensor(crystal(polar_deg=0))),[1.5,1.5])
        angle=np.radians(60.)
        n_e=3./np.sqrt(2.25*np.sin(angle)**2+4*np.cos(angle)**2)
        np.testing.assert_allclose(schur_indices(uniaxial_tensor(crystal(polar_deg=60.))),[1.5,n_e])
        self.assertEqual(material_reference_index(mat),1.5)
        output=evaluate_material(mat,1.55)
        self.assertNotIn('n',output);self.assertNotIn('k',output)
        np.testing.assert_allclose(output['epsilon_relative_xyz'],expected,atol=1e-14)

    def test_reject_optical_gain_dispersion_out_of_range_and_scalar_film(self):
        for change in ({'k':.01},{'poles':[]},{'epsilon_inf':1.},{'n_ordinary':.99},{'n_extraordinary':float('nan')},
                       {'polar_deg':-1},{'azimuth_deg':361},{'n_ordinary':True}):
            with self.subTest(change=change),self.assertRaises(ValueError):validate_material(crystal(**change))
        with self.assertRaisesRegex(ValueError,'isotropic'):
            film_spectrum({'material':crystal(),'wavelengths_um':[1.55],'thickness_um':1.,'incident_index':1.,'substrate_index':1.})

    def test_native_waveguide_admission_and_tensor_binding_stay_lossless(self):
        cfg=example_uniaxial_layout().model_dump()
        project=normalize_project(cfg);self.assertEqual(project.compile().model_dump(),cfg)
        self.assertTrue(project.compile().layout()['native_uniaxial'])
        for changes in ({'solver':'fdtdx','device':'cpu'},{'solver':'fdtdx','device':'gpu'},
                        {'field_probe_um':None},{'interface_sampling':'yee-average'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):LayoutStudy.model_validate({**cfg,**changes})
        changed=copy.deepcopy(cfg);changed['geometry']['objects'][0]['refractive_index']=2.
        with self.assertRaisesRegex(ValueError,'preview'):LayoutStudy.model_validate(changed)

    def test_birefringent_jones_power_phase_and_axis_reversal(self):
        w=np.array([1.45,1.55,1.65])
        for angle in (0,30,45):
            r,t=slab_jones(1.5,2,60,angle,1,w)
            for refl,trans in zip(r,t):
                np.testing.assert_allclose(refl.conj().T@refl+trans.conj().T@trans,np.eye(2),atol=1e-13)
            rp,tp=slab_jones(1.5,2,60,-angle,1,w)
            np.testing.assert_allclose(t[:,0,1],-tp[:,0,1],atol=1e-13)
            np.testing.assert_allclose(r[:,0,0],rp[:,0,0],atol=1e-13)
        r,t=slab_jones(1.5,1.5,60,45,1,w)
        np.testing.assert_allclose(r[:,0,1],0,atol=1e-14)
        np.testing.assert_allclose(t[:,0,0],t[:,1,1],atol=1e-14)


class TensorProvenanceTests(unittest.TestCase):
    @staticmethod
    def sample():
        mat=crystal()
        labels=np.zeros((7,7,7),dtype=np.uint8)
        labels[1:6,1:6,1:6]=1
        eps=np.asarray(uniaxial_tensor(mat))
        inv=np.linalg.inv(eps)
        row={key:mat[key] for key in ('n_ordinary','n_extraordinary','polar_deg','azimuth_deg')}
        row.update(label=1,object_id='test-solid',material_id=mat['id'],homogeneous_cells=27,axis_frame='scene Cartesian',
                   epsilon_relative_xyz=eps.tolist(),native_inverse_epsilon_xyz=inv.tolist(),maximum_inverse_error=0.,position_um=[0.,0.,0.])
        meta={'config':{'geometry':{'objects':[{'id':'test-solid','material_id':mat['id']}],'materials':[mat]}},
              'geometry_translation':{'native_uniaxial':True,'grid':[7,7,7],'label_xyz_sha256':hashlib.sha256(labels.tobytes()).hexdigest()},
              'dielectric_tensors':[row]}
        data={'design_object_labels':labels.transpose(2,1,0),'tensor_sample_labels':np.array([1],dtype=np.int16),
              'tensor_sample_positions_um':np.zeros((1,3)),'tensor_native_inverse_xyz':inv.reshape(1,3,3)}
        for axis in 'xyz':data['design_'+axis+'_um']=np.arange(-3.,4.)
        return data,meta

    def test_native_constitutive_readout_and_corrupt_sample_rejection(self):
        data,meta=self.sample()
        self.assertEqual(len(tensor_records(data,meta)),1)
        for field in ('angle','native','position','missing','checksum','orphan','material','empty'):
            data,meta=self.sample()
            if field=='angle':meta['config']['geometry']['materials'][0]['azimuth_deg']+=1.
            elif field=='native':data['tensor_native_inverse_xyz'][0,1,0]+=.05
            elif field=='position':data['tensor_sample_positions_um'][0,0]=2.5
            elif field=='missing':meta['dielectric_tensors']=[]
            elif field=='checksum':data['design_object_labels'][0,0,0]=1
            elif field=='orphan':data['tensor_sample_labels'][0]=2
            elif field=='material':meta['dielectric_tensors'][0]['material_id']='wrong'
            else:meta['dielectric_tensors'][0]['homogeneous_cells']=0
            with self.subTest(field=field),self.assertRaises(ValueError):tensor_records(data,meta)

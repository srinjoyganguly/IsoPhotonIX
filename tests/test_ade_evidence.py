import copy
import math
import unittest

import numpy as np

from backend.ade_evidence import validate_ade
from backend.causal_layout import example_causal_layout
from backend.layout_grid import rasterize


class AuxiliaryEvidenceTests(unittest.TestCase):
    def setUp(self):
        cfg=example_causal_layout().model_dump();cfg.update(solver='fdtdx',device='cpu',resolution=16)
        spec,axes,eps,labels=rasterize(cfg,include_labels=True)
        c=299792458.;dt=.99/(math.sqrt(3)*16e6*c);count=round(cfg['duration_fs']*1e-15/dt)
        t=dt*1e15*np.arange(count+1);xyz=np.tile([.3,.5,-.2],(len(t),1));xyz[0]=0
        models={v['id']:v for v in cfg['geometry']['materials']}
        table=np.zeros((3,1,3),dtype=np.float32);rows=[]
        w=2*np.pi*c*1e6/cfg['wavelength_um'];rot=np.exp(-1j*dt*w)
        for i,obj in enumerate(cfg['geometry']['objects'],1):
            m=models[obj['material_id']];p=m['poles'][0]
            w0=2*np.pi*c*1e6*p['resonance_per_um'];gamma=2*np.pi*c*1e6*p['gamma_per_um']
            den=1+gamma*dt/2
            table[i,0]=[(2-w0**2*dt**2)/den,(-1+gamma*dt/2)/den,p['delta_epsilon']*(w0*dt)**2/den]
            a,b,g=table[i,0].astype(float)
            discrete=m['epsilon_inf']+g/(rot-a-b/rot)
            analytic=m['epsilon_inf']+p['delta_epsilon']*w0**2/(w0**2-w**2-1j*w*gamma)
            cell=tuple(np.argwhere(labels==i)[0])
            rows.append(dict(label=i,object_id=obj['id'],material_id=m['id'],assigned_cells=int((labels==i).sum()),
                position_um=[axis[k] for axis,k in zip(axes,cell)],native_epsilon=[discrete.real,discrete.imag],
                analytic_epsilon=[analytic.real,analytic.imag],complex_error=abs(analytic-discrete)))
        self.config=cfg
        self.data={'probe_times_fs':t,'probe_electric':xyz,'ade_c1_c2_c3_by_label':table,'design_object_labels':labels.T,
                   'design_epsilon':eps.T,'raw_epsilon':eps.T.copy(),
                   'raw_fields':np.broadcast_to(xyz[-1,:,None,None,None],(3,*eps.T.shape)).copy(),
                   **{'raw_'+a+'_um':v-.5/cfg['resolution'] for a,v in zip('xyz',axes)},
                   **{'design_'+a+'_um':v for a,v in zip('xyz',axes)}}
        self.meta=dict(solver='fdtdx',device='cpu',actual_device='cpu:0',device_name='cpu',
            performance={'device':'cpu:0','platform':'cpu','device_kind':'cpu'},
            material_grid_check={'cells':eps.size,'maximum_absolute_error':0.},
            time_steps=count,actual_duration_fs=t[-1],
            field_probe={'position_um':cfg['field_probe_um']},
            source={'type':'Ey soft electric point dipole, native ramped sinusoid','position_um':spec['source_um'],'requested_um':cfg['source_um']},
            geometry_translation=spec,material_probes=rows,dispersive_update={'pole_count':1,'time_step_seconds':dt,
            'maximum_absolute_coefficient_error':1e-7,'labels_present':[0,1,2]})

    def test_native_evidence_and_fixed_source_are_distinct(self):
        self.assertIn('material-dependent',validate_ade(self.data,self.meta,self.config)['source_convention'])
        self.meta['source']['type']='Ey fixed impressed electric point current, native ramped sinusoid'
        with self.assertRaisesRegex(ValueError,'source evidence'):
            validate_ade(self.data,self.meta,self.config)

    def test_rejects_corrupt_geometry_coefficients_clock_and_material_response(self):
        for name,corrupt in [('design_object_labels',lambda a:a.__setitem__((0,0,0),1)),
                ('ade_c1_c2_c3_by_label',lambda a:a.__setitem__((1,0,2),.039)),
                ('probe_times_fs',lambda a:a.__setitem__(3,a[3]+.0001))]:
            changed={**self.data,name:self.data[name].copy()};corrupt(changed[name])
            with self.subTest(name=name),self.assertRaises(ValueError):
                validate_ade(changed,self.meta,self.config)
        bad=copy.deepcopy(self.meta);bad['material_probes'][0]['native_epsilon'][0]+=.01
        with self.assertRaisesRegex(ValueError,'constitutive'):
            validate_ade(self.data,bad,self.config)


    def set_fixed_current(self):
        m=self.meta; source=m['source']
        position=tuple(m['geometry_translation']['source_grid_index'][::-1])
        native=float(self.data['raw_epsilon'][position])
        dt=m['dispersive_update']['time_step_seconds']
        period=self.config['wavelength_um']*1e-6/299792458.
        steps=np.arange(min(m['time_steps'],round(5*period/dt)+2))
        profiles=-np.cos(2*np.pi*steps*dt/period)*np.clip(steps*dt/(4*period),0.,1.)
        idx=int(np.argmax(abs(profiles)))
        kick=-(.99/math.sqrt(3))*profiles[idx]/native
        source.update(type='Ey fixed impressed electric point current, native ramped sinusoid',
            current_check=dict(test_step=idx,source_label=int(self.data['design_object_labels'][position]),
                 profile_sample=profiles[idx],epsilon_inf=native,expected_zero_field_delta_Ey=kick,actual_zero_field_delta_Ey=kick))

    def test_rejects_zero_kick_false_target_and_empty_or_inconsistent_trace(self):
        self.set_fixed_current()
        bad=copy.deepcopy(self.meta)
        bad['source']['current_check'].update(test_step=0,profile_sample=0.,expected_zero_field_delta_Ey=0.,actual_zero_field_delta_Ey=0.)
        with self.assertRaisesRegex(ValueError,'nonzero'):
            validate_ade(self.data,bad,self.config)
        for key,val in [('actual_device','cuda:0'),('device_name','other')]:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'target'):
                validate_ade(self.data,{**self.meta,key:val},self.config)
        for key in ('raw_fields','probe_electric'):
            values=self.data[key].copy()
            values.fill(0)
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_ade({**self.data,key:values},self.meta,self.config)
        with self.assertRaisesRegex(ValueError,'axes'):
            validate_ade({**self.data,'raw_z_um':self.data['raw_z_um']+.01},self.meta,self.config)

    def test_real_source_dielectric_roundoff_is_separate_from_current_tolerance(self):
        position=tuple(self.meta['geometry_translation']['source_grid_index'][::-1])
        self.data['raw_epsilon'][position]-=3e-6
        self.meta['material_grid_check']['maximum_absolute_error']=float(abs(self.data['raw_epsilon']-self.data['design_epsilon']).max())
        self.set_fixed_current()
        row=validate_ade(self.data,self.meta,self.config)
        self.assertEqual(row['source_convention'],'verified fixed impressed current')
        wrong=copy.deepcopy(self.meta)
        wrong['source']['current_check']['epsilon_inf']=float(self.data['design_epsilon'][position])
        with self.assertRaisesRegex(ValueError,'current impulse'):
            validate_ade(self.data,wrong,self.config)
        self.data['raw_epsilon'][position]-=.001
        with self.assertRaisesRegex(ValueError,'placement bound'):
            validate_ade(self.data,self.meta,self.config)

    def test_fully_obscured_oscillators_require_visible_physical_material(self):
        cfg=copy.deepcopy(self.config)
        buried=cfg['geometry']['objects'][0]
        cover=copy.deepcopy(buried);cover.update(id='static-cover',name='Static cover',refractive_index=1.5)
        del cover['material_id']
        cfg['geometry']['objects']=[buried,cover]
        with self.assertRaisesRegex(ValueError,'cover all dispersive'):
            rasterize(cfg,include_labels=True)

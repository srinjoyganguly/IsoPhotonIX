import numpy as np
import unittest

from scripts.grating_xz_geometry import CASES,DX,component_section,flat_cases,inverse,planes,settings
from scripts.grating_xz_analysis import face_power


class GratingSamplingTests(unittest.TestCase):
    def test_analytic_silicon_area_is_conserved_per_component_under_grouping(self):
        baseline=None
        for case in ('native','coarse-x','coarse-z','coarse-xz','shift-x','shift-z','native-wide'):
            g=settings(case)
            for axis in range(3):
                si=component_section(g,axis,return_silicon=True)
                # The sample origin lies at integer or half Yee offset; exact integrated
                # lead length therefore differs by half a cell on unshifted x components.
                if case=='native':
                    if baseline is None:baseline={}
                    baseline[axis]=si.sum()*DX**2
                expected=baseline[axis]+g['margin_um']*(g['ridge_um']+g['film_um'])
                assert np.isclose(si.sum()*DX**2,expected,rtol=0,atol=3e-13)
        assert abs(baseline[0]-(3*.26+8*.620*(.8*.26+.2*.10)+(8-8*.620)*.10))<1e-13


    def test_factorial_changes_only_its_own_known_edges_and_preserves_port_fixtures(self):
        for case in CASES:
            g=settings(case);m=inverse(g);p=planes(g)
            assert m.shape==(3,*g['shape'])
            assert np.all(m>0) and np.all(m<=1)
            assert np.array_equal(m[:,:,[0],:],m[:,:,[-1],:])
            for ref,side in zip(flat_cases(g),('left','right')):
                if g['state']!='pattern':continue
                gi=settings(ref);mi=inverse(gi);pi=planes(gi)
                a,o=p['source'][0][2],pi['source'][0][2]
                depth=p['source'][1][2]
                assert np.array_equal(m[:,p[side][0][0],:,a:a+depth],
                                      mi[:,pi[side][0][0],:,o:o+depth])
            assert p['actual_contour_um']['x']==[-1,6]
            assert np.allclose(p['actual_contour_um']['z'],[-2.4875,1.2625])
        base=component_section(settings('native'),1)
        x=component_section(settings('coarse-x'),1)
        z=component_section(settings('coarse-z'),1)
        assert np.any(base!=x) and np.any(base!=z)
        np.testing.assert_allclose(x[:80],base[:80],rtol=0,atol=1e-12)
        assert np.any(z[:80]!=base[:80])


    def test_analytic_traveling_wave_flux_on_signed_faces(self):
        for face,expected in [('left',1.),('right',1.),('top',1.),('bottom',-1.)]:
            nx,nz=(1,7) if face in ('left','right') else (7,1)
            p=np.zeros((2,3,6,nx,8,nz),complex)
            p[:,:,1]=2j
            if nx==1:p[:,:,5]=1j
            else:p[:,:,3]=-1j*expected
            # Seven endpoint-inclusive samples span six fine intervals. Periodic y has eight full weights.
            np.testing.assert_allclose(face_power(p,face),expected*6*8*DX**2)


    def test_unsupported_coupon_settings_are_rejected(self):
        with self.assertRaises(ValueError):settings('native',3)
        with self.assertRaises(ValueError):settings('unknown')


class CouponAnalysisTests(unittest.TestCase):
    def test_analytic_te_guide_budget_reflection_subtraction_and_dark_phase_mask(self):
        from scripts.grating_xz_geometry import WAVES
        from scripts.grating_xz_analysis import observe
        import copy
        nf=len(WAVES);ones=np.ones((3,nf));amp=np.zeros((3,nf,2),complex)
        amp[:,:,0]=1;amp[:,:,1]=.01j
        port={'plane_sha256':'strip','ey_fraction':np.ones(nf),'y_variation':0.,
              'neff':np.full(nf,2.),'independent_neff':np.full(nf,2.),'z_edge_energy_fraction':np.zeros(nf)}
        stage={'meta':{'config':{'state':'ridge','duration_um_c':180.},'time_windows':[1,2,3],'ports':{'left':port,'right':port},'source_profile_sha256':'source',
                       'source_material_sha256':'strip','residual_field_norm':1e-10},
               'amp':{'left':amp.copy(),'right':amp.copy()},'field_y':np.zeros(nf),
               'flux':{'left':ones.copy(),'right':ones.copy(),'bottom':0*ones,'top':0*ones}}
        flat=observe(stage,stage,stage)
        assert flat['valid'].all() and not flat['r_phase'].any()
        dev=copy.deepcopy(stage);dev['meta']['config']['state']='pattern'
        dev['amp']['right'][:,:,0]=.8j
        dev['amp']['left'][:,:,1]-=.1
        dev['flux'].update(left=.99*ones,right=.64*ones,top=.25*ones,bottom=-.1*ones)
        o=observe(dev,stage,stage)
        assert o['r_phase'].all() and o['t_phase'].all()
        np.testing.assert_allclose(o['windows']['t'],.8j)
        np.testing.assert_allclose(o['windows']['r'],-.1)
        np.testing.assert_allclose(o['windows']['imbalance'],0,atol=1e-15)
        dev['flux']['top'][0,:]+=.1
        dev['amp']['right'][0,:,0]+=.1j
        o=observe(dev,stage,stage)
        assert not o['checks']['time_flux'].any()
        assert not o['checks']['time_complex'].any()
        assert not o['valid'].any()

    def test_registration_and_interaction_independently_control_dominance(self):
        from scripts.grating_xz_analysis import deltas
        full=np.ones(5,bool)
        cases={'boundary_control':{'valid':full}}
        def make(x):
            return {'windows':{'T':np.tile(x,(3,1))},'valid':full}
        for case,value in [('native',.5),('coarse-x',.53),('coarse-z',.501),('coarse-xz',.531),
                           ('shift-x',.531),('shift-z',.502)]:
            cases[case]=make([value]*5)
        assert deltas(cases,'T')['classification']==['x']*5
        cases['shift-x']=make([.55]*5)
        assert deltas(cases,'T')['classification']==['mixed']*5
        cases['coarse-z']['valid']=np.zeros(5,bool)
        assert deltas(cases,'T')['classification']==['unqualified']*5


class NativeCouponFieldReaderTests(unittest.TestCase):
    def test_full_detector_axes_gate_and_reciprocal_overlap_are_preserved(self):
        from pathlib import Path
        import json
        import tempfile
        from scripts.grating_xz_analysis import load_stage,observe
        from scripts.grating_xz_gpu import file_sha
        from scripts.grating_xz_geometry import WAVES,PROTOCOL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);g=settings('ridge-z1s0');p=planes(g)
            fields={};modes={}
            for face in ('left','right','top','bottom'):
                fields[face]=np.zeros((3,len(WAVES),6,*p[face][1]),np.complex64)
                if face in ('left','right'):
                    depth=p['source'][1][2]
                    e=np.zeros((len(WAVES),3,8,depth),np.complex64)
                    h=e.copy();e[:,1]=1;h[:,2]=1
                    modes[face+'_mode_e']=e;modes[face+'_mode_h']=h
                    lo,hi=p['mode_local_z']
                    fields[face][:,:,1,0,:,lo:hi]=1
                    fields[face][:,:,5,0,:,lo:hi]=1
            raw=root/'ridge-z1s0-t1.npz'
            np.savez_compressed(raw,wavelength_um=WAVES,**fields,**modes)
            port=dict(plane_sha256='fixture',ey_fraction=[1.]*len(WAVES),y_variation=0.,neff=[2.]*len(WAVES),
                      independent_neff=[2.]*len(WAVES),z_edge_energy_fraction=[0.]*len(WAVES))
            meta=dict(config=g,ports={'left':port,'right':port},sources={PROTOCOL:file_sha(PROTOCOL)},
                      source_profile_sha256='fixture',source_material_sha256='fixture',raw_sha256=file_sha(raw),
                      residual_field_norm=0.,time_windows=[.8,.9,1.])
            raw.with_suffix('.json').write_text(json.dumps(meta))
            stage=load_stage(root,'ridge-z1s0',1)
            np.testing.assert_allclose(stage['amp']['left'][:,:,0],.5,rtol=1e-6)
            np.testing.assert_allclose(stage['amp']['left'][:,:,1],0.,atol=1e-7)
            o=observe(stage,stage,stage)
            np.testing.assert_allclose(o['windows']['left_net'],1.,atol=1e-6)
            assert o['valid'].all()


class CouponReferencePlaneTests(unittest.TestCase):
    def test_fixed_and_coupon_boundary_gauges_for_known_dispersive_ports(self):
        from scripts.grating_xz_analysis import flat_beta,interior_coefficients
        from scripts.grating_xz_geometry import WAVES
        k=2*np.pi/WAVES
        def synthetic(n0):
            n=n0-.35*(WAVES-1.55)
            a=np.zeros((3,len(WAVES),2),complex);a[:,:,0]=1
            b=a.copy();b[:,:,0]=np.exp(7j*k*n)
            return {'amp':{'left':a,'right':b},'meta':{'ports':{'left':{'neff':n}}}},k*n
        ridge,br=synthetic(2.8);film,bf=synthetic(2.2)
        found,mask=flat_beta(ridge);assert mask.all()
        np.testing.assert_allclose(found,np.broadcast_to(br,found.shape),atol=1e-13)
        t=.4+.2j;r=-.01+.1j
        row={'windows':{'t':np.tile(t*np.exp(1j*(br+1.04*bf)),(3,1)),
                        'r':np.tile(r*np.exp(2j*br),(3,1))},'t_phase':np.ones(5,bool),'r_phase':np.ones(5,bool)}
        meta=interior_coefficients(row,ridge,film)
        assert all(meta['all_window_branch_valid'])
        np.testing.assert_allclose(row['windows']['interior_t'],t,atol=1e-13)
        np.testing.assert_allclose(row['windows']['interior_r'],r,atol=1e-13)


class CouponReceiptTests(unittest.TestCase):
    def test_all_registered_axes_masks_and_references_survive_portable_summary(self):
        from pathlib import Path
        from unittest.mock import patch
        import tempfile
        from scripts.grating_xz_analysis import summarize
        from scripts.grating_xz_geometry import WAVES

        def fixture(_data,case,scale):
            g=settings(case,scale);nf=len(WAVES)
            n=np.full(nf,2.0);phase=7*2*np.pi*n/WAVES
            a=np.zeros((3,nf,2),complex);a[:,:,0]=1
            b=a.copy();b[:,:,0]=np.exp(1j*phase)
            unit=np.ones((3,nf))
            port=dict(plane_sha256='cross-section',ey_fraction=[1.]*nf,y_variation=0.,neff=n.tolist(),
                      independent_neff=n.tolist(),z_edge_energy_fraction=[0.]*nf)
            perf={'acquisition_id':case,'platform':'gpu','cuda_event_elapsed_seconds':1.}
            m=dict(config=g,ports={'left':port,'right':port},time_windows=[[.8,80],[.9,90],[1.,100]],
                source_profile_sha256='mode',source_material_sha256='strip',raw_sha256='synthetic-fixture',
                residual_field_norm=0.,silicon_area_um2_per_unit_transverse_length_xyz_components=[1.]*3,
                versions={},performance=perf,sources={},device_kind='synthetic device',wall_s=1.,
                material_sha256='synthetic material',jax_allocator_byte_counters={},memory_scope='test',timing_scope='test',
                source_native_neff=2.,source_native_y_variation=0.,contour_um={},placed_boundaries={})
            return {'key':case+'-t1','native_sha256':'fixture','meta':m,'amp':{'left':a,'right':b},
                'flux':{'left':unit,'right':unit,'top':0*unit,'bottom':0*unit},
                'field_y':np.zeros(nf),'other_polarization':np.zeros(nf)}
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.grating_xz_analysis.load_stage',fixture):
            d=Path(tmp);r=summarize(d,d/'receipt.json',d/'field.npz')
            assert len(r['native_acquisitions'])==14
            assert r['cases']['coarse-z']['ridge_reference']=='ridge-z2s0-t1'
            assert r['cases']['native-wide']['film_reference']=='film-z1s0-t1'
            assert r['factorial']['T']['classification']==['small']*5
            assert r['factorial']['r']['classification']==['unqualified']*5
            with np.load(d/'field.npz') as n:
                assert n['interior_t'].shape==(14,3,5)
                assert n['interior_r_phase_valid'].shape==(14,5)
                assert n['valid'].all()


class CouponPeriodicBasisTests(unittest.TestCase):
    def test_full_period_has_identical_edge_and_interior_collocation(self):
        from scripts.grating_xz_gpu import periodic_y_basis
        from scripts.grating_xz_geometry import WAVES
        from backend.adapters.fdtdx_ports3d_adapter import collocate_mode
        nf=len(WAVES);e=np.zeros((nf,3,1,8,20),complex);h=e.copy()
        e[:,1]=1;h[:,2]=1
        ec,hc=periodic_y_basis(e,h,[2.5]*nf,WAVES,5e-17)
        np.testing.assert_allclose(ec[:,:,0],ec[:,:,3])
        np.testing.assert_allclose(hc[:,:,0],hc[:,:,3])
        finite_e,_=collocate_mode(e[0],h[0],2*np.pi*2.5*DX/WAVES[0],2*np.pi*299792458e6*5e-17/WAVES[0])
        self.assertEqual(float(ec[0,1,0,3].real),1.)
        self.assertEqual(float(finite_e[1,0,3].real),.5)

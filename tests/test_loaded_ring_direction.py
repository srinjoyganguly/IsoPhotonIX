"""Direct manufactured direction, cancellation, Yee alignment, and disjoint spatial controls."""
import importlib.util
from types import SimpleNamespace
import unittest
import numpy as np

from scripts.loaded_ring_direction import FRACTIONS,PLANES,SurfaceDFT,WAVELENGTHS,configuration
from scripts.loaded_ring_direction_analysis import axial_index,direction_result,group_error,norm_flux,power_form,healthy


def traveling(sign):
    x,z=np.meshgrid(np.linspace(-1,1,14),np.linspace(-1,1,18),indexing='ij')
    ex=np.exp(-3*(x*x+z*z));ez=.22*(x+.2j)*ex
    yh=2.4
    profile=np.array([ex,ez,sign*yh*ez,-sign*yh*ex])
    profile=profile/np.sqrt(abs(norm_flux(profile)))
    return np.exp(sign*2j*np.pi*yh*np.asarray(PLANES)/WAVELENGTHS[3])[:,None,None,None]*profile


class CircleReadoutTests(unittest.TestCase):
    def test_two_measured_counter_states_recover_amplitudes_and_flux(self):
        f,r=traveling(1),traveling(-1);a=np.array([1.2+.3j,-.2+.5j]);d=a[0]*f+a[1]*r
        self.assertAlmostEqual(norm_flux(f[1]),1.)
        self.assertAlmostEqual(norm_flux(r[1]),-1.)
        np.testing.assert_allclose(power_form(f[1],r[1]),0,atol=1e-14)
        out=direction_result(d,f,r)
        estimate=out['coefficients_real_imag'][:,0]+1j*out['coefficients_real_imag'][:,1]
        np.testing.assert_allclose(estimate,a,atol=1e-13)
        np.testing.assert_allclose(out['power_plus_minus'],abs(a)**2,atol=1e-13)
        self.assertAlmostEqual(out['poynting_net'],abs(a[0])**2-abs(a[1])**2)
        np.testing.assert_allclose(axial_index(f,WAVELENGTHS[3],1),2.4)
        np.testing.assert_allclose(axial_index(r,WAVELENGTHS[3],-1),2.4)
        self.assertTrue(healthy(out))

    def test_signed_phase_branch_recovers_above_principal_nyquist_and_rejects_wrong_launch(self):
        field=traveling(1)[1]
        for sign in (-1,1):
            f=np.exp(sign*2j*np.pi*3.4*np.asarray(PLANES)/WAVELENGTHS[3])[:,None,None,None]*field
            np.testing.assert_allclose(axial_index(f,WAVELENGTHS[3],sign),3.4)
        self.assertTrue(np.isnan(axial_index(traveling(-1),WAVELENGTHS[3],1)).all())

    def test_interior_mismatch_and_wrong_signed_bases_are_rejected(self):
        f,r=traveling(1),traveling(-1);d=f+.3*r
        d[1,0]=np.flip(d[1,0],axis=0)*np.asarray([(-1.)**i for i in range(d.shape[-2])])[:,None]
        fit=direction_result(d,f,r)
        self.assertGreater(fit['heldout_field_error'],.15)
        self.assertFalse(healthy(fit))
        self.assertFalse(direction_result(d,r,f)['usable'])
        self.assertEqual(group_error(f[1],f[1]),0)

    def test_disjoint_block_dft_reaches_exact_windows_and_physical_coordinates(self):
        ports=[dict(start=[3,5,1],size=[4,1,5])]
        waves=np.array([1.51,1.55]);obs=SurfaceDFT(ports,waves,origin=(-2,-3,-1),dx=.1)
        n=103;dt=.05;obs.start(dt,n);rng=np.random.default_rng(12)
        fields=rng.normal(size=(n,1,4,4,5))
        for start in range(0,n,13):obs.accumulate(fields[start:start+13])
        out=obs.arrays()
        for i,frac in enumerate(FRACTIONS):
            stop=int(n*frac);phase=np.exp(2j*np.pi*np.arange(1,stop+1)[None,:]*dt/waves[:,None])
            actual=(dt*phase@fields[:stop].reshape(stop,-1)).reshape(len(waves),1,4,4,5)
            np.testing.assert_allclose(out['surface_EH_y'][i],actual,atol=1e-12)
        np.testing.assert_allclose(out['surface_z_um'][0],-1+.1*(1.5+np.arange(5)))
        np.testing.assert_allclose(out['surface_y_um'],[-2.5])

    def test_every_halo_inside_propagating_volume_and_nominal_planes_unchanged(self):
        g=configuration('ring');self.assertEqual([p['start'] for p in g['ports']],g['geometry']['ports'])
        for case in ('ring','straight-plus','straight-minus','east-plus','east-minus','west-plus','west-minus'):
            cfg=configuration(case);lo=cfg['geometry']['pml'];shape=np.asarray(cfg['geometry']['shape'])
            self.assertTrue(all(np.all(np.array(p['start'])-1>=lo) and np.all(np.array(p['start'])+p['size']<shape-lo) for p in cfg['observer_ports']))

    @unittest.skipUnless(importlib.util.find_spec('fdtdx') and importlib.util.find_spec('jax'),'Native FDTDX environment required')
    def test_native_interpolator_collocates_manufactured_affine_yee_components(self):
        import jax.numpy as jnp
        from fdtdx.core.physics.curl import interpolate_fields
        axes=np.indices((9,10,11),dtype=float)
        eoff=((.5,0,0),(0,.5,0),(0,0,.5));hoff=((0,.5,.5),(.5,0,.5),(.5,.5,0))
        def make(offset,t):
            return np.stack([1.7*(axes[0]+x)-.3*(axes[1]+y)+.8*(axes[2]+z)+4*i+t for i,(x,y,z) in enumerate(offset)])
        ports=[dict(start=[2,4,3],size=[4,1,5])]
        obs=SurfaceDFT(ports)
        new=SimpleNamespace(E=jnp.asarray(make(eoff,1.0)),H=jnp.asarray(make(hoff,1.5)))
        old=SimpleNamespace(H=jnp.asarray(make(hoff,.5)))
        f=np.asarray(obs.sample(new,old,interpolate_fields,jnp))[0]
        x,z=np.meshgrid(np.arange(2,6),np.arange(3,8)+.5,indexing='ij')
        v=1.7*x-.3*4+.8*z+1
        np.testing.assert_allclose(f,np.stack([v,v+8,v,v+8]),rtol=1e-6,atol=2e-6)

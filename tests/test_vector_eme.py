"""Independent Maxwell invariants for complex modes, tracking and reciprocal vector scattering."""
import copy
import importlib.util
import unittest
import numpy as np
from backend.open_vector_modes import solve_vector_section
from backend.vector_eme import track_modes,vector_network,port_powers,section_field


def plane(index,pol):
    e=np.zeros((3,4,4),complex);h=np.zeros_like(e)
    e[1:]=np.asarray(pol)[:,None,None];h[1]=-index*e[2];h[2]=index*e[1]
    norm=(.5*np.sum((e[1]*h[2].conj()-e[2]*h[1].conj()).real))**.5
    return dict(E=e/norm,H=h/norm,beta=index*4.,n_eff=index,dA=1.)


class VectorNetworkTests(unittest.TestCase):
    def test_physical_fresnel_and_reciprocal_projection(self):
        a=[plane(1.5,[1,0]),plane(1.5,[0,1])]
        b=[plane(2.,[1,0]),plane(2.,[0,1])]
        for method in ['reciprocal','reciprocal-reverse','field-least-squares']:
            net=vector_network([a,b],[0.,0.],projection=method)
            np.testing.assert_allclose(net['S'][:2,:2],-np.eye(2)/7,atol=1e-14)
            for flux in port_powers([a,b],net['S']):
                self.assertAlmostEqual(flux['reflection'],1/49);self.assertAlmostEqual(flux['transmission'],48/49)
            E,H=section_field(a,net['forward_left'][0,:,0],net['backward_right'][0,:,0],0.,0.)
            Er,Hr=section_field(b,net['forward_left'][1,:,0],net['backward_right'][1,:,0],0.,0.)
            np.testing.assert_allclose(E[1:],Er[1:],atol=1e-14);np.testing.assert_allclose(H[1:],Hr[1:],atol=1e-14)

    def test_loss_and_reference_plane(self):
        modes=[plane(1.6+.003j,[1,0])]
        net=vector_network([modes,modes],[3.,4.])
        exp=np.exp(1j*4*(1.6+.003j)*7)
        self.assertAlmostEqual(net['S'][1,0],exp);self.assertAlmostEqual(net['S'][0,1],exp)
        for p in port_powers([modes,modes],net['S']):self.assertAlmostEqual(p['transmission'],abs(exp)**2)
        with self.assertRaisesRegex(ValueError,'amplify'):
            vector_network([[plane(1.6-.003j,[1,0])]], [7.])

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'Native SciPy sparse worker required')
    def test_permutation_gauge_and_degenerate_subspace(self):
        a=[plane(1.7,[1,0]),plane(1.5,[0,1])]
        reordered=[dict(m,E=m['E']*np.exp(.7j),H=m['H']*np.exp(.7j)) for m in a[::-1]]
        match=track_modes(a,reordered)
        self.assertEqual(match['indices'],[1,0]);self.assertEqual(match['ambiguous'],[False,False])
        np.testing.assert_allclose(match['gauge_rotation'],-.7,atol=1e-12)
        a=[plane(1.7,[1,0]),plane(1.7,[0,1])]
        b=[plane(1.7,[1,1]),plane(1.7,[-1,1])]
        match=track_modes(a,b)
        self.assertEqual(match['ambiguous'],[True,True]);np.testing.assert_allclose(match['subspace_cosines'],1.,atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'Native SciPy sparse worker required')
    def test_complete_degenerate_reactive_shell_has_no_real_port_power(self):
        n=16;k0=2*np.pi/1.55;expected=np.sqrt((2*n*np.sin(np.pi/n))**2-k0**2)
        modes=solve_vector_section(dict(index=[1.,0.],size_um=[None,None]),span_um=[1.,1.],grid=[n,n],
              wavelength_um=1.55,background_index=[1.,0.],pml_um=0.,guess_index=1.01,mode_count=10,allow_reactive=True)
        decaying=[m for m in modes if m['reactive']]
        self.assertEqual(len(decaying),8)
        for m in decaying:
            e,h=m['E'],m['H'];flux=.5*m['dA']*np.sum(e[1]*h[2].conj()-e[2]*h[1].conj())
            self.assertAlmostEqual(m['beta'].imag,expected,places=10)
            self.assertAlmostEqual(flux.real,0.,places=12);self.assertAlmostEqual(abs(flux.imag),1.,places=12)
            self.assertLess(m['residual'],1e-8)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'Native SciPy sparse worker required')
    def test_uniform_complex_native_eigenpairs(self):
        n=1.7+.002j
        found=solve_vector_section({'index':[n.real,n.imag],'size_um':[None,None]},span_um=[2.,2.],grid=[16,16],
                 pml_um=0.,wavelength_um=1.55,background_index=[1.,0.],guess_index=1.71,mode_count=2)
        for m in found:
            self.assertLess(abs(m['n_eff']-n),1e-8);self.assertLess(m['residual'],1e-8)
        self.assertLess(max(abs(v['transmission']-np.exp(-4*np.pi*n.imag*20/1.55)) for v in
                       port_powers([found],vector_network([found],[20.])['S'])),1e-8)


@unittest.skipUnless(importlib.util.find_spec('pydantic'),'Controller validation stack required')
class VectorProjects(unittest.TestCase):
    def test_finite_geometry_compiled_without_project_mutation(self):
        from backend.vector_eme_project import vector_example
        from backend.project import normalize_project
        from backend.vector_eme_geometry import vector_spec
        project=normalize_project(vector_example().model_dump());baseline=project.model_dump()
        geometry=copy.deepcopy(baseline);geometry['geometry']['objects'][1]['size']['y']=.37
        actual=normalize_project(geometry).compile().model_dump()
        self.assertEqual(vector_spec(actual)['sections'][1]['size_um'],[.37,.22])
        self.assertEqual(project.model_dump(),baseline)
        geometry['geometry']['objects'][1]['position']['x']-=.03
        with self.assertRaisesRegex(ValueError,'touching'):normalize_project(geometry).compile()

    def test_open_lossy_and_gpu_admission(self):
        from backend.vector_eme_project import vector_example,VectorEmeStudy
        s=vector_example('lossy').model_dump()
        self.assertGreater(s['pml_um'],0);self.assertEqual(s['geometry']['materials'][0]['k'],.001)
        with self.assertRaises(ValueError):VectorEmeStudy.model_validate(s|dict(device='gpu'))
        with self.assertRaisesRegex(ValueError,'lossless periodic'):VectorEmeStudy.model_validate(s|dict(auxiliary_mode_count=2))
        with self.assertRaisesRegex(ValueError,'three grid cells'):VectorEmeStudy.model_validate(s|dict(pml_um=.01))

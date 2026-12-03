"""Independent optical limits for dielectric interface quadrature and measured film powers."""
import unittest
import numpy as np

from backend.material_comparison import compare_optical_tables, film_flux
from backend.strip_quadrature import interface_mode_areas


class OpticalInterfaceTests(unittest.TestCase):
    def test_dielectric_slab_analytic(self):
        for dz in (.1,.05):
            y=np.arange(20)*.1-1
            z=np.arange(round(2/dz))*dz-1
            for height in (.45,.60):
                epsilon=np.where(np.abs(z)<height/2,9.,2.)[None,:]
                e=np.zeros((3,len(y),len(z)),dtype=complex)
                e[0]=.7+.2j
                e[2]=(.2+1.3j)/epsilon
                d=e*epsilon
                intensities=np.array([abs(.7+.2j)**2+abs(.2+1.3j)**2/index**2 for index in (2,9)])
                areas=2*np.array([2-height,height])
                exact=(areas@intensities)**2/(areas@intensities**2)
                for order in (3,4):
                    result=interface_mode_areas(y,z,e,d,width_um=None,height_um=height,epsilon_core=9.,epsilon_cladding=2.,order=order)
                    for value in result.values():self.assertAlmostEqual(value,exact,places=12)

    def test_uniform_limit_and_global_phase(self):
        axis=np.arange(8)*.25-1
        e=np.ones((3,8,8))*np.exp(.19j)
        area=interface_mode_areas(axis,axis,e,2*e,width_um=.73,height_um=.81,epsilon_core=2.,epsilon_cladding=2.)
        for value in area.values():self.assertAlmostEqual(value,4.,places=13)

    def test_film_independent_four_equation_solution(self):
        for m in (1.,2.,3.662+.004864j,3.663+.006j):
            for wavelength in (.81,.83):
                q=np.exp(2j*np.pi*m/wavelength)
                # Unknowns are reflected, internal forward/backward, and transmitted E amplitudes.
                system=[(1,-1,-1,0),(-1,-m,m,0),(0,q,1/q,-1),(0,m*q,-m/q,-1)]
                r,u,v,t=np.linalg.solve(system,[-1,-1,0,0])
                expected=(abs(r)**2,abs(t)**2,1-abs(r)**2-abs(t)**2)
                np.testing.assert_allclose(list(film_flux(m,wavelength,1.).values()),expected,atol=3e-14)

    def test_rounding_does_not_resolve_disjoint_measurements(self):
        sample=dict(name='a',wavelength_um=[.81],n=[3.662],k=[.004864])
        result=compare_optical_tables(sample,sample|dict(k=[.007]),k_step_left=.0000001,k_step_right=.001)
        row=result['rows'][0]
        self.assertIsNone(row['rounded_k']['joint_interval'])
        self.assertAlmostEqual(row['rounded_k']['infeasible_gap'],.00063595)
        self.assertAlmostEqual(row['rounded_minimum_worst_absolute_k_error'],.000817975)
        with self.assertRaises(ValueError):compare_optical_tables(sample,sample|dict(wavelength_um=[.811]))
        with self.assertRaises(ValueError):compare_optical_tables(sample,sample|dict(k=[float('nan')]))

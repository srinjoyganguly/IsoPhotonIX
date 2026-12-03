"""Analytic and file-format controls for the archived transverse mode reconstruction."""
import struct
import unittest

import numpy as np

from scripts.audit_ring_filed_mode import area_operator, numeric, overlap
from scripts.ring_detuning_budget import phase_slopes
from scripts.ring_yee_phase import axial_index


class RingSourceReconstruction(unittest.TestCase):
    def test_column_major_complex_array(self):
        field=np.array([[1+6j,2+5j,3+4j],[4+3j,5+2j,6+1j]])
        flat=field.ravel("F")
        data=b"E yComp\0"+struct.pack("<8I",6,4,1,2,3,1,0,1)+flat.real.astype("<f8").tobytes()+flat.imag.astype("<f8").tobytes()
        np.testing.assert_array_equal(numeric(data,"E yComp"),field)
        with self.assertRaises(ValueError):
            numeric(data.replace(struct.pack("<I",6),struct.pack("<I",5),1),"E yComp")

    def test_phase_gauge_and_uniform_area(self):
        field=[np.array([[1,2],[3j,4j]],complex),np.ones((2,2))]
        self.assertAlmostEqual(overlap(field,[f*(-2+3j) for f in field],[np.ones((2,2))]*2),1)
        y=np.linspace(3.27,3.94,25);z=np.linspace(-.26,.41,25)
        edges=lambda p: np.r_[p[0]-(p[1]-p[0])/2,(p[1:]+p[:-1])/2,p[-1]+(p[-1]-p[-2])/2]
        for eps in area_operator((y,z,edges(y),edges(z)),1.,1.):
            np.testing.assert_allclose(eps,1.,atol=1e-14)

    def test_homogeneous_discrete_dispersion(self):
        k0,dx,dt,n=2*np.pi/1.55,.05,.023,2.
        ngrid=axial_index(n,k0,dx,dt)
        self.assertAlmostEqual(np.sin(ngrid*k0*dx/2)/dx,n*np.sin(k0*dt/2)/dt,14)
        self.assertAlmostEqual(axial_index(n,k0,1e-8,1e-8),n,12)

    def test_nondispersive_circular_phase_delay(self):
        circumference=22.;index=2.
        waves=circumference*index/np.array([29,28,27])
        for slope in phase_slopes(waves,circumference/(2*np.pi)):
            self.assertAlmostEqual(slope["loaded_group_index"],index,12)


if __name__=="__main__":
    unittest.main()

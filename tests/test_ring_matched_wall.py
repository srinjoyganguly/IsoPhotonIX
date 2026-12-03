import unittest

import numpy as np


class MatchedRingWallAnalyticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scripts import check_ring_matched_wall as study
        except ModuleNotFoundError as exc:
            if exc.name in ("scipy","tidy3d","jax","fdtdx","matplotlib"):
                raise unittest.SkipTest(f"Scientific solver runtime required: {exc.name}") from exc
            raise
        cls.study=study

    def test_homogeneous_cell_integration_and_polar_orientation(self):
        # Unit uniform E in both Cartesian directions is retained in every entirely outside cell.
        coeff=np.array([[1.,0.],[1.,0.],[1.,0.]])
        actual=self.study.averages(5.75,.25,1.,3.,coeff,self.study.QUAD[16])
        np.testing.assert_allclose(actual[0],np.eye(2),rtol=0,atol=3e-15)
        np.testing.assert_allclose(actual[1],np.eye(2),rtol=0,atol=3e-15)

    def test_exact_solid_dielectric_cylinder_limit(self):
        eps=self.study.EPS
        coeff,jump=self.study.polar_solution(0,5.)
        self.assertLess(jump,1e-12)
        actual=self.study.averages(1.,1.,0,5.,coeff,self.study.QUAD[16])
        np.testing.assert_allclose(actual[0],2*np.eye(2)/(1+eps),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(actual[1],eps*actual[0],rtol=1e-12,atol=1e-12)

    def test_annulus_two_interfaces_and_host_clean_cavity(self):
        coeff,res=self.study.polar_solution(3,5)
        self.assertLess(res,1e-12)
        actual=self.study.averages(.2,-.3,3,5,coeff,self.study.QUAD[16])
        np.testing.assert_allclose(actual[0],coeff[0,0]*np.eye(2),rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual[1],actual[0],rtol=0,atol=1e-12)


if __name__=="__main__":
    unittest.main()

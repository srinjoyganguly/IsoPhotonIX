import unittest
import numpy as np

from scripts import review_arc_arrival as arrival


class Arrival(unittest.TestCase):
    def test_increasing_path_and_backward_propagation(self):
        centre = 65.6
        west = np.array(arrival.times(centre,24,0.,1.5))
        downstream = np.array(arrival.times(centre,24,-.75,1.5))
        far = np.array(arrival.times(centre,24,0.,2.))
        self.assertTrue((downstream > west).all())
        np.testing.assert_array_equal(far[:2],west[:2])
        self.assertTrue((west[2:] < far[2:]).all())
        self.assertAlmostEqual(west[1]-west[0],3/.28)
        self.assertGreater(west[0],west[3])

    def test_keep_full_denominator_and_complex_interference(self):
        t = np.arange(1.,11.)
        a = np.ones((10,4,1,1))
        a[:,1:3] = 0
        b = a.copy()
        a[:3] *= .5
        a[3:] *= 2
        kernel = np.ones((36,10),complex)
        scale_a,scale_b = np.full(36,1j), np.ones(36)
        spec = [arrival.arc.transform(v,kernel,w) for v,w in ((a,scale_a),(b,scale_b))]
        cut, fractions = arrival.split(t,4.,kernel,(a,b),(scale_a,scale_b),spec,2)
        # B=10, A(early)=-1.5j, B(early)=3. Hybrid spectrum=7-1.5j.
        np.testing.assert_allclose(cut[:36,0],1-abs(7-1.5j)**2/100)
        np.testing.assert_allclose(cut[:36,1],abs(-3-1.5j)/10)
        np.testing.assert_allclose(cut[36:,0],.225)
        np.testing.assert_allclose(fractions,.75/(.75+7))
        with self.assertRaises(ValueError):
            arrival.split(t,1.,kernel,(a,b),(scale_a,scale_b),spec,2)

    def test_nonfinite_and_zero_are_not_successes(self):
        data = np.ones((54,4))
        data[:,:2] = .05,.15
        self.assertFalse(arrival.failed(data).any())
        data[0,1] += 1e-8
        self.assertEqual(arrival.failed(data).sum(),1)
        for value in (0.,np.nan):
            data[-1,3] = value
            with self.assertRaises(ValueError):
                arrival.failed(data)

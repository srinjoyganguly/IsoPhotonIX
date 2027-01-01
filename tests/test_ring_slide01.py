from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("scipy"),"requires the rail eigensolver")
class Slide(unittest.TestCase):
    def test_calibration_cannot_change_the_raw_result(self):
        from scripts.review_slide16 import score
        d=np.zeros((4,16,2))
        d[0,8:]=.00051
        checks=score((k,d,np.arange(1.,5.),1.,np.linspace(.95,1.05,9),True)
                     for k in ("half","quarter","zero"))
        self.assertEqual(checks["raw"]["zero"][1][:2],[0,72])
        self.assertEqual(checks["calibrated"]["zero"][1][:2],[648,648])
        self.assertAlmostEqual(checks["calibrated"]["quarter"][1][2],.1)
        self.assertEqual(checks["controls"]["half"]["miss"],[[True]*2,[False]*2])

    def test_period_and_masks(self):
        from scripts.ring_slide01 import slab,mask_checks
        for r in (24,28):
            self.assertLessEqual(mask_checks(r),1e-10)
            for diagonal in (False,True):
                a,b=[slab(r,1.45,.25,diagonal,x) for x in (.125,1.125)]
                np.testing.assert_allclose(a[0],b[0],rtol=0,atol=1e-10)
                np.testing.assert_allclose(a[1],b[1],rtol=0,atol=1e-10)
                self.assertGreater(abs(a[0]-slab(r,1.45,.25,diagonal,.25)[0]).max(),1e-5)

    def test_placement_coverage(self):
        from scripts.ring_slide01 import cases
        sequence=list(cases())
        self.assertEqual(len(set(sequence)),len(sequence))
        solved={}
        for r,i,c,h,m,d in sequence:
            key=(r,i,c,h)
            if d:
                self.assertIn(m,solved[key])
            else:
                solved.setdefault(key,set()).add(m)
        self.assertEqual(len(solved),48)
        for (_,i,_,_),p in solved.items():
            self.assertEqual(p|({0,4} if i else {0}),set(range(8)))

    def test_alternating_offsets_without_average_bias(self):
        from scripts.review_slide01 import integrate
        # A zero eight-point mean must not hide a failed even/odd comparison.
        d=np.zeros((4,8,2))
        d[:,::2]=.00026
        d[:,1::2]=-.00026
        result=integrate([(k,d,np.array([330.,345.]),0.,np.zeros(9),k=="cross") for k in ("within","cross")])
        self.assertFalse(any(result["passed"].values()))
        self.assertEqual(8,result["controls"]["cross"]["holdout_misses"])
        self.assertEqual(0,result["groups"]["all"]["values"]["cross"]["rules"]["cubic"]["windows"]["max_error"])

    def test_wrong_polarisation(self):
        from scripts.review_slide01 import inspect
        sample=dict(index=1.93,trace=[[1.93,.65,.999,1.,0.,0.]],gradient=0.,margin=0.)
        with self.assertRaises(ValueError):
            inspect(sample,1)

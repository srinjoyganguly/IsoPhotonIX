import unittest


class Scale(unittest.TestCase):
    def test_prior_and_reserves(self):
        from scripts.review_buffer01 import admit, LIMITS
        row=dict(steps=1440,peak_kib=1844240,peak_board_mib=4200,baseline_mib=2200)
        admit(44,row,dict(LIMITS))
        for key in LIMITS:
            for value in (None,True,LIMITS[key]-1):
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    admit(44,row,{**LIMITS,key:value})
        for change in (dict(steps=1584),dict(peak_kib=3300*1024),
                       dict(peak_board_mib=2200),dict(peak_board_mib=5400)):
            with self.assertRaises(ValueError):
                admit(44,dict(row,**change),LIMITS)
        self.assertRaises(ValueError,admit,48,row,LIMITS)

    def test_exact_profile_boundary(self):
        from fractions import Fraction as F
        from scripts.verify_buffer_profiles import metrics
        fine=[10,16,8]
        self.assertTrue(metrics([11,16,8],fine)[2])  # 441/420
        self.assertFalse(metrics([11+F(1,10**20),16,8],fine)[2])
        self.assertTrue(metrics([20,1],[20,0])[2])
        self.assertFalse(metrics([20,-1-F(1,10**20)],[20,0])[2])
        self.assertFalse(metrics([-10,-16,-8],fine)[2])
        self.assertRaises(ValueError,metrics,[0],[0])

    def test_exact_trilinear(self):
        from fractions import Fraction as F
        import numpy as np
        from scripts.verify_buffer_profiles import trace
        x,y,z=np.indices((32,16,16))
        field=(2*x-31)+2*(2*y-15)+3*(2*z-15)
        lines=trace(field/8,4)
        self.assertEqual(lines["axis"],[F(i,40) for i in range(101)])
        self.assertEqual(lines["1.5"],[F(3,2)+F(i,25) for i in range(-50,51)])

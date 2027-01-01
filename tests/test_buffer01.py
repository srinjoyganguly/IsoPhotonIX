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

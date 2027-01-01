import unittest

from scripts.check_transfer_offsets import grating, ring


class Transfer(unittest.TestCase):
    def test_unloaded_offset_and_controls(self):
        cases = {}
        for mode,bias,windows,registered in ring():
            self.assertEqual((len(windows),len(registered)),(216,24))
            cases[mode] = tuple(sum(v<=.30 for v in y) for y in (windows,registered))
            if mode=="offset":
                self.assertAlmostEqual(bias,-.001088760700342313,places=13)
                self.assertAlmostEqual(max(windows),.08360035032,places=9)
        self.assertEqual(cases,dict(raw=(18,8),offset=(216,24),reverse=(0,0),gain=(144,16)))

    def test_gain_intersection(self):
        data = {key:(lo,hi,err) for key,lo,hi,err in grating()}
        self.assertEqual(len(data),9)
        self.assertEqual({key for key,(lo,hi,_) in data.items() if lo<=hi},
                         {("fixed","favourable"),("wide","favourable")})
        self.assertAlmostEqual(data["both","favourable"][2],.021483439875522747,places=13)
        self.assertAlmostEqual(data["wide","nominal"][2],.02244622423611594,places=13)

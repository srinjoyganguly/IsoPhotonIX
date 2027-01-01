import unittest

from scripts.comb_mat01 import adjacent


class OrderSpacing(unittest.TestCase):
    def test_nearest_dips_and_shared_endpoints(self):
        self.assertEqual(adjacent([300],[0],[-300]),[0])
        self.assertEqual(adjacent([300],[0],[-270]),[0])
        self.assertEqual(adjacent([300],[0],[-269]),[])
        self.assertEqual(adjacent([300],[0,80],[-300]),[])
        self.assertEqual(adjacent([-200,500],[-500,200],[-100]),[-500,200])

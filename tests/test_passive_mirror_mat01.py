from contextlib import redirect_stdout
from io import StringIO
import unittest

from scripts import passive_mirror_mat01 as p


class InputFluxBound(unittest.TestCase):
    def test_rounding_and_feasibility(self):
        with redirect_stdout(StringIO()) as log:
            p.check(p.m.DOC/"mirror-mat01.json.gz")
        self.assertEqual(len(log.getvalue().splitlines()),16)
        data = list(p.bounds())
        target = p.F(5,10**6)
        nominal = list(p.m.enclosure())
        self.assertGreater(nominal[11][3],target)
        self.assertTrue(all(z[2]>target for z in nominal[:11]))
        self.assertLess(max(data[11:]),target)
        self.assertLess(max(data[12:]),nominal[11][2])

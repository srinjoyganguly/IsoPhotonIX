import unittest

from scripts.limit_weakmpb30 import compare


class Mesh(unittest.TestCase):
    def test_history(self):
        rows=[dict(n=n,ok=True) for n in [0,1e-4,0,8e-5]]
        r=compare(rows,0)
        self.assertTrue(r["local"])
        self.assertFalse(r["successive"])
        self.assertFalse(compare(rows,-1e-10)["local"])
        rows[1]["n"]=7e-5
        self.assertTrue(compare(rows,0)["successive"])
        rows[2]["ok"]=False
        self.assertFalse(compare(rows,0)["local"])
        rows[2].update(ok=True,n=-1e-10)
        self.assertFalse(compare(rows,0)["latest"])
        with self.assertRaises(ValueError):
            compare(rows[1:],0)

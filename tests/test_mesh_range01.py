import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.review_mesh_range01 import interval, verify_csv


class MeshRangeTest(unittest.TestCase):
    def test_reversed_and_tied(self):
        a=np.zeros(101)
        b=a.copy()
        b[[1,30,31,60]]=[3,-4,4,1]
        x=interval(a,b,31,30)
        self.assertEqual((x["count"],x["maximum"],x["relative_l2"]),(2,30,1))
        self.assertAlmostEqual(x["rms"],4)
        self.assertAlmostEqual(x["share_squared"],32/42)
        self.assertIsNone(interval(b,a,30,31)["relative_l2"])
        self.assertIsNone(interval(a,a,0,100)["share_squared"])
        for pair in [(0,0),(-1,42),(42,101)]:
            with self.assertRaises(ValueError):
                interval(a,b,*pair)

    def test_export(self):
        header="sample,marker,x_um,y_um,z_um,coarse_cells_per_um,fine_cells_per_um,actual_fs,coarse_Ey_au,fine_Ey_au,fine_minus_coarse_au"
        rows="0,B,0,0,0,16,20,60,3,2,-1\n1,A,1,0,0,16,20,60,1,2,1"
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"trace.csv"
            def check(body):
                path.write_text(header+"\n"+body+"\n")
                return verify_csv(path,[0,1],[0,0],[16,20],60,[3,1],[2,2],(1,0))
            self.assertEqual(len(check(rows)),64)
            for body in (rows[:-2]+",0",rows.replace("B","A"),rows.splitlines()[0],
                         rows.replace("60","59"),rows.replace(",16,20",",20,16"),rows+"\n"+rows):
                with self.assertRaises(ValueError):
                    check(body)

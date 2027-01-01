from importlib.util import find_spec
from itertools import combinations
import unittest

import numpy as np

from scripts import chip_mat01 as m


class Transfer(unittest.TestCase):
    def test_integer_grid_and_exclusive_ties(self):
        self.assertEqual(m.point("1.23","1.235"),(1230,1235))
        with self.assertRaises(ValueError):
            m.point("1.2315","1")
        events = [[[-40,40],[-40]], [[-70],[-71]], [[-10],[-10]], [[420],[420]]]
        z = m.decisions(events)
        self.assertEqual(z.shape,(2,5,4))
        np.testing.assert_array_equal(z[:,0],[[1,1,1,0],[1,0,1,0]])
        self.assertFalse(z[:,3].any())
        self.assertTrue(z[:,-1,2].all())

    def test_enumerate_all_joint_then_layout(self):
        xy = np.array([[0,0],[0,1],[0,2],[0,3],[0,4],[2,3],[1,3]],np.int64)
        ok = np.random.default_rng(21).integers(0,2,size=(7,7)).astype(bool)
        a,b = m.choices(xy,ok)
        for i in range(7):
            def rank(pair):
                size = max(sum((xy[j]-xy[k])**2) for j,k in combinations([i,*pair],2))
                return (not ok[i,list(pair)].all(),size,pair)
            pairs = list(combinations(sorted(set(range(7))-{i}),2))
            self.assertEqual(tuple(a[i]),min(pairs,key=rank))
            self.assertEqual(tuple(b[i]),min(pairs,key=lambda p:rank(p)[1:]))
        keep = m.disjoint(a)
        self.assertEqual(len(set(keep)|set(a[keep].ravel())),3*len(keep))

    @unittest.skipUnless(find_spec("scipy"),"Requires optional SciPy")
    def test_scale_and_limit(self):
        db = np.full(1201,-25.)
        db[599:602] -= [5,8,5]
        levels = 10**((db-30)/10)
        self.assertEqual(m.gallery([db],False)[1],m.gallery([levels],True)[1])
        self.assertEqual(m.gallery([db],False)[1],[[[0],[0]]])
        self.assertTrue(m.gallery([db],True)[0][0])
        db[0] = 100.
        self.assertTrue(m.gallery([db],False)[0][0])

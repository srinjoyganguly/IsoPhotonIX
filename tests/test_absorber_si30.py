import gzip
import json
import unittest

import numpy as np

from scripts import score_absorber_si30 as s


class Absorber(unittest.TestCase):
    def test_flux(self):
        a = np.ones((1603,8))
        a[:,0] = np.arange(len(a))/8
        a[:,4:] = [2,4,-3,1]
        np.testing.assert_array_equal(s.losses(a),[[2,-1,1]]*3)

    def test_shift(self):
        for k,ok in [([1.2,1.2],True),([.7,.8],True),([1.1,1.2],False),
                     ([1.2,.8],False),([.8,-1],False),([np.nan,.8],False)]:
            self.assertEqual(s.shift(np.array(k),np.ones(2))[0],ok)

    def test_checkpoint(self):
        d = dict(test='id',mesh=24)
        f = s.w.checkpoint_call(lambda p,t,data:data)
        self.assertEqual(f(None,None,d),dict(pilot='id',mesh=24))
        self.assertEqual(d['test'],'id')

    def test_receipt(self):
        f = s.w.PLAN.with_name('absorber-si30.json.gz')
        d = json.loads(gzip.decompress(f.read_bytes()))
        self.assertEqual(d['plan'],s.w.PIN)
        self.assertEqual(d['scorer'],s.sha(s.__file__))
        self.assertEqual(d['worker'],s.sha(s.w.__file__))
        self.assertEqual(len(d['stages']),33)
        self.assertEqual(d['cartesian'][0],[108,0])

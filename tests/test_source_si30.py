"""Check the analytic Helmholtz projector independently of PyMeep."""
import gzip
import json
import unittest

import numpy as np

from scripts import clock_si30 as c


class Electrostatic(unittest.TestCase):
    def test_two_edge_source(self):
        for n in (4,5):
            d = np.zeros((3,n,n,n))
            d[1,0,[0,-1],0] = .5
            a = c.s.longitudinal(d)
            self.assertAlmostEqual(a[1,0,[0,-1],0].mean(),c.s.projection(n),14)
            np.testing.assert_allclose(c.s.longitudinal(a),a,rtol=0,atol=1e-14)
            self.assertAlmostEqual((a*(d-a)).sum(),0.,14)
        self.assertEqual(c.dipole(0),c.s.P0)

    def test_missed_current_limit(self):
        for name,key in (('source','currents'),('clock','cases')):
            path = c.PLAN.with_name(name+'-si30.json.gz')
            v = json.loads(gzip.decompress(path.read_bytes()))
            self.assertFalse(v['passed'])
            if name=='source':
                for a in v['interventions']:
                    self.assertTrue(a['passed'] and all(a['energy_windows']))
                    self.assertEqual(a['primary_passes'],[24,24])
                    self.assertLess(a['residual_ratio'],.1)
            else:
                self.assertTrue(all(a['passed'] for a in v['rings']))
            rows = v[key] if name=='source' else v[key].values()
            self.assertEqual([r['r'] for r in rows if not r['passed']],[24])
        for row in rows:
            self.assertLess(abs(row['jump'][1]),1e-9)
            self.assertLess(abs(row['periodic'][1]),1e-8)
            self.assertGreater(abs(row['periodic'][0]),.03)

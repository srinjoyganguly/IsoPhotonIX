"""Fixed controls for generalised planar coating gradients and process rules."""
import gzip
import json
import unittest

import numpy as np

from scripts import shape_si30 as f


class StackControls(unittest.TestCase):
    def test_margins_and_shapes(self):
        self.assertAlmostEqual(f.margin(3),f.m.TOTAL)
        self.assertLess(f.margin(5),5*f.m.LOW)
        self.assertGreater(f.margin(4),4*f.m.LOW)
        self.assertEqual(len(list(f.starts(np.ones(6)))),65)
        np.testing.assert_allclose(f.noise(3)[-28:]*2.5,f.earlier.c.NOISE[1:])

    def test_three_layer_limit(self):
        x = np.array(f.earlier.read()['solution']['x'][:6])
        w = np.array(f.m.inputs()[1])
        for t,p in f.CHANNELS:
            r,g = f.earlier.c.response(x,w,t,p)
            expected = f.earlier.c.NOISE/2.5
            R,G = f.response(np.r_[x,2.5],w,expected,t,p)
            np.testing.assert_allclose(R,r,atol=1e-13,rtol=0)
            np.testing.assert_allclose(G[...,:6],g,atol=1e-12,rtol=0)
            np.testing.assert_allclose(G[...,6],np.einsum('ijk,ik->ij',g[...,3:],expected),atol=1e-12,rtol=0)

    def test_all_derivatives(self):
        w = np.array(f.m.inputs()[1])
        for l in range(2,5):
            stress = f.noise(l)
            x = np.r_[np.linspace(2.9,1.4,l),np.full(l,.076),2.1]
            def values(x):
                return f.constraints(x,w,stress,np.arange(l)[::-1])[0]
            a = f.constraints(x,w,stress,np.arange(l)[::-1])[1]
            h = 1e-6
            b = np.stack([(values(x+e)-values(x-e))/(2*h) for e in np.eye(len(x))*h],axis=1)
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-5)

    def test_frozen_geometry_and_radius(self):
        path = f.PLAN.with_name('shape-si30-design.json.gz')
        data = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(data['script'],f.m.sha(f.__file__))
        self.assertEqual(data['protocol'],f.m.sha(f.PLAN))
        self.assertEqual(data['chosen'],0)
        self.assertEqual(sum(r[2] for r in data['outcomes']),7)
        for label,i in data['selected'].items():
            x = np.array(data['best'][str(i)]['x'])
            n,d = f.split(x)
            self.assertEqual(len(d),int(label))
            self.assertLessEqual(sum(d),f.margin(len(d))+1e-12)
            self.assertGreaterEqual(min(d),f.m.LOW-1e-12)
            w = np.array(f.m.inputs()[1])
            v = f.constraints(x,w,f.noise(len(d)),np.argsort(n[1:-1]))[0]
            self.assertGreaterEqual(min(v),-1e-9)

    def test_rejections_remain_visible(self):
        from scripts import score_shape_si30 as score

        path = f.PLAN.with_name('shape-si30-validation.json.gz')
        data = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(data['design'],score.PIN)
        self.assertEqual(data['script'],f.m.sha(score.__file__))
        self.assertFalse(data['passed'])
        self.assertEqual(len(score.FRESH),256)
        self.assertFalse(set(score.FRESH)&set(f.earlier.FRESH))
        for row in [data['prior'],*data['rows'].values()]:
            self.assertTrue(row['valid'])
            self.assertTrue(np.all(np.array(row['means'])<=f.m.LIMITS))
            self.assertFalse(row['passed'])
            for law,control in zip(row['laws'],data['prior']['laws']):
                self.assertEqual(law['joint'],control['joint']+law['gain']-law['loss'])
                self.assertLess(law['lower'],.98)
                self.assertEqual(law['lower'],f.earlier.c.old.s.lower(law['joint']))

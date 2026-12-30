import gzip
import json
import unittest

import numpy as np

from scripts import score_third_si30 as t


class ConditionalLayer(unittest.TestCase):
    def test_harmonic_and_interval(self):
        x = t.fit.controls()[1]
        n,d = t.s.split(x)
        f = t.fit
        rng = np.random.default_rng(34761)
        layers = d+rng.normal(0,.006,(1024,3))
        model = f.harmonic(n,layers[:,0,None],layers[:,1,None])
        low,high = f.window(model,d[2])
        c,P,k = model
        harmonic = c+2*(P*np.exp(1j*k*layers[:,2,None])).real
        R = np.stack([t.m.matrix(n,layers,f.W,*ch)[0] for ch in f.CHANNELS])
        np.testing.assert_array_equal(harmonic[...,0].swapaxes(1,2)<=0,R<=.02)
        t3 = layers[:,2,None]
        np.testing.assert_array_equal(((t3>=low)&(t3<=high))[:,0],(R<=.02).all((0,2)))

    def test_inputs_and_no_wavelength_overlap(self):
        starts = list(t.fit.starts())
        self.assertEqual(len(starts),192)
        self.assertEqual(len({tuple(np.argsort(x[:3])) for x in starts}),6)
        self.assertEqual(len(t.W),1024)
        for w in [t.fit.W,t.old.FRESH,1.45+(np.arange(512)+.5)*.2/512]:
            self.assertGreater(abs(w[:,None]-t.W).min(),.00009)
        lower = t.s.earlier.c.old.s.lower
        self.assertLess(lower(8052),.98)
        self.assertGreaterEqual(lower(8053),.98)

    def test_frozen_result_and_ends(self):
        f = t.fit.PLAN.with_name('third-si30-validation.json.gz')
        d = json.loads(gzip.decompress(f.read_bytes()))
        self.assertEqual(d['script'],t.m.sha(t.__file__))
        self.assertEqual(d['cpp'],t.m.sha(t.CPP))
        self.assertEqual(d['design'],t.PIN)
        self.assertEqual(d['excluded'],[True,True])
        self.assertEqual(len(d['proof']),8)
        for key in ['two','three','choice']:
            self.assertTrue(d[key]['valid'])
            self.assertFalse(d[key]['passed'])
        n,v = t.s.split(t.selected())
        u = np.random.Generator(np.random.PCG64(84240)).standard_normal((8192,4))
        for i,z in enumerate([3*u[:,:1]+2*u[:,1:],np.sqrt(13)*u[:,1:]]):
            R,T = t.m.matrix(n,v+z/1000,t.W[[0,-1]],45,False)
            np.testing.assert_allclose(R+T,1,atol=1e-11,rtol=0)
            a = (R>.02)
            self.assertEqual(a.sum(0).tolist(),[[1,886],[29,549]][i])
            self.assertEqual(a.any(1).sum(),[887,562][i])
            for key,j in [('two','gain'),('three','vs_three')]:
                law = d['choice']['laws'][i]
                gain,loss = law[j] if key=='three' else (law[j],law['loss'])
                self.assertEqual(d[key]['laws'][i]['joint']+gain-loss,law['joint'])

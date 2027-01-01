import unittest

import numpy as np

from scripts import bend01 as b


class LengthTransfer(unittest.TestCase):
    def test_splice(self):
        def profile(x,length):
            # A ramp on each rigid bend with both uniform ends flat.
            return np.clip(abs(abs(x)-4.75)-length/2,0,3)
        for m in b.MESHES:
            for offset in (0,.5):
                x = (np.arange(-11*m,11*m)+offset)/m
                for length in (1,2,3):
                    shifted = b.slide(profile(x,2),x,m,length)
                    np.testing.assert_allclose(shifted,profile(x,length),rtol=0,atol=2e-15)
        with self.assertRaises(AssertionError):
            b.slide(x,x,m,1)  # Cannot discard a varying end.
        with self.assertRaises(ValueError):
            b.translate(0,0)

    def test_modal_phase(self):
        s = np.array([[0,1],[1,0]],complex)
        delta = np.array([[.7,-.3],[.1,.1]])
        full,split = b.transfer(s,delta)
        np.testing.assert_allclose(split,[[1j*np.sin(.5),np.cos(.5)],[1,0]],atol=1e-14)
        np.testing.assert_allclose(full,split*np.exp(1j*np.array([[.2],[.1]])),atol=1e-14)
        np.testing.assert_allclose(b.transfer(full,-delta)[0],s,atol=1e-14)
        with self.assertRaisesRegex(ValueError,"Weak parity"):
            b.transfer(np.ones_like(s),delta)
        with self.assertRaises(ValueError):
            b.transfer(s,np.full_like(delta,np.nan))
        with self.assertRaises(ValueError):
            b.transfer(s,delta[:1])


class LengthReview(unittest.TestCase):
    def test_strength(self):
        from scripts.review_bend01 import compare,changes
        x = np.asarray([[.4,.05,.1,.5]],complex)
        y = x*np.exp(1j*np.asarray([[.14,.1,.8,.02]]))
        self.assertEqual(compare(x,y)[:2],["fpfp",4])
        p,dp,n,h,dh = changes(x,y,x,y)
        self.assertEqual((p,n,h),(4,2,2))
        self.assertLess(max(dp,dh),1e-14)

    def test_first_half(self):
        from scripts.review_bend01 import segment_prediction
        lead = np.asarray([8.,9.,10.])
        beta = lead[:,None]+np.asarray([.2,-.1])
        base = np.ones((10,2,2,3))
        for length in (1,3):
            seg = segment_prediction(base,length,beta,lead)
            phase = (length-2)*(beta.T-lead)
            np.testing.assert_allclose(seg[[1,3,6,8]],1,atol=1e-14)
            for j in (0,1):
                np.testing.assert_allclose(seg[:, :, j].prod(axis=0),np.exp(2j*phase),atol=1e-14)


class LengthClock(unittest.TestCase):
    def test_joint(self):
        from scripts.clock_bend01 import good
        self.assertFalse(good([[72,1,.001,.001],[80,1,.001,.001]]))
        self.assertFalse(good([[80,1,.0021,.0021],[88,1,.001,.001]]))
        self.assertTrue(good([[80,1,.002,.002],[88,1,.001,.001]]))

    def test_four_and_auxiliary(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts import clock_bend01 as d
        try:
            import meep as mp
        except ImportError:
            self.skipTest("Requires PyMeep")
        mp.verbosity(0)
        def setup():
            s = mp.Simulation(cell_size=mp.Vector3(4,2,2),dimensions=3,resolution=8,
                boundary_layers=[mp.PML(.5)],sources=[mp.Source(mp.GaussianSource(.6,fwidth=.16,cutoff=6),
                mp.Ey,mp.Vector3(-1,0,0))],symmetries=[mp.Mirror(mp.Z)],Courant=.5)
            s.init_sim()
            mon = {i:s.add_flux(.6,.08,3,mp.FluxRegion(center=mp.Vector3((i-13)/16),
                 size=mp.Vector3(0,1,1),direction=mp.X),decimation_factor=1) for i in range(26)}
            return s,mon
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src/"audit"
            out.mkdir()
            original = dict(mesh=8)
            a,x = setup()
            first = b.c.clock(mp,a,x,src,original)
            raw = src/"fields.npz"
            b.c.native.atomic_archive(raw,**b.c.data(a,x))
            b.c.native.atomic_json(src/"stage.json",dict(key=original,stage=first,raw=b.c.sha(raw),cpu=[0],peak=1))
            key = dict(original,earlier=[b.c.sha(src/"stage.json"),first["steps"]])
            d.seed(src,out,key)
            s,mon = setup()
            result = b.c.clock(mp,d.Guard(mp,s,mon,src,out,key),mon,out,key)
            self.assertEqual(result["steps"],first["steps"])
            self.assertTrue(result["resumes"])
            b.c.native.atomic_json(out/"stage.json",dict(stage=result))
            self.assertLessEqual(d.check(out,key),.002)
            self.assertTrue(b.c.read(out/"ports.json")["same"])
            from scripts import clock16_bend01 as fast
            out = src/"short"
            out.mkdir()
            launch = dict(mesh=8,earlier=None)
            for repeated in (False,True):
                short,probes = setup()
                guarded = d.Guard(mp,short,probes,src,out,launch)
                run = fast.clock(mp,guarded,probes,out,launch)
                self.assertEqual(run["steps"],first["steps"])
                self.assertEqual(run["history"],first["history"])
                self.assertEqual(bool(run["resumes"]),repeated)
                self.assertEqual([a[0] for a in run["series"]],list(range(256,1537,256)))
                b.c.native.atomic_json(out/"stage.json",dict(stage=run))
                self.assertLessEqual(d.check(out,launch),.002)
                sample = b.c.data(short,probes)
                for k,v in b.c.data(a,x).items():
                    self.assertEqual(sample[k].tobytes(),v.tobytes())

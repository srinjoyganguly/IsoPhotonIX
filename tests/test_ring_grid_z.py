import copy
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import unittest

import numpy as np

from scripts.prepare_ring_grid_z import check_forecast
from scripts.ring_grid_z import index_pair, slopes
from scripts.ring_grid_state import RingState, validate


class Synthetic(NamedTuple):
    fields: dict
    detector_states: dict

    def aset(self,name,value):
        return self._replace(**{name:value})


class GridTests(unittest.TestCase):
    def test_full_discrete_minus_continuous_and_bending_correction(self):
        check_forecast()
        sample=lambda n,b:dict(straight=dict(full=n,continuous=n-.02),
                               curved={"1":dict(tracked=True,mode=dict(neff=b))})
        a,b=sample(2.21,2.184),sample(2.2,2.18)
        self.assertAlmostEqual(index_pair(a,b,None),.01)
        self.assertAlmostEqual(index_pair(a,b,"1"),.004)
        b["curved"]["1"]["tracked"]=False
        with self.assertRaises(ValueError):
            index_pair(a,b,"1")
        peaks=[1/(.66-i*.01) for i in range(3)]
        np.testing.assert_allclose(slopes(peaks,3.1),[100/(6.2*math.pi)]*2)
        with self.assertRaises(ValueError):
            slopes(peaks[::-1],3.1)

    def test_clock_and_window_identity(self):
        b=dict(interval=128,stride=2,chunk=1,samples=300)
        perf=dict(steps=256,synchronized=2,events=1,step_batches=128)
        w=dict(start=0,end=256,file="window-256.npz",performance=perf)
        m=dict(binding=b,windows=[w],end=256,state_file="yee-256.npz")
        validate(m,b)
        for error in (dict(step_batches=1),dict(events=0),dict(synchronized=float("nan"))):
            altered=copy.deepcopy(m)
            altered["windows"][0]["performance"].update(error)
            with self.assertRaises(ValueError):
                validate(altered,b)
        for error in (dict(binding={}),dict(end=128),dict(windows=[w,w]),dict(state_file="../yee-256.npz")):
            with self.assertRaises(ValueError):
                validate({**m,**error},b)

    @unittest.skipUnless(find_spec("jax"),"JAX CPU checkpoint round trip")
    def test_synthetic_cpu_restart_and_pilot(self):
        import jax
        import jax.numpy as jnp
        device=jax.devices("cpu")[0]
        def state(n):
            with jax.default_device(device):
                return (jnp.int32(n),Synthetic({"v":jnp.arange(4,dtype=jnp.float32)+n},{"m":jnp.int32(-n)}))
        def advance(s,links):
            n=int(s[0])+1
            new=state(n)
            return new,(new[1].fields["v"],new[1].detector_states["m"])
        def start(root,meta="sample"):
            timing=SimpleNamespace(stage_id="synthetic",step_s=0.,event_s=0.,step_calls=0)
            return RingState(root,device,meta,1,1,300,timing)
        def record(session,n):
            session.timer.step_s+=3.
            session.timer.event_s+=2.
            session.timer.step_calls+=128
            s=state(n)
            return session.close_window(s,([np.arange(n)],[np.arange(n)*-1],[np.ones(4)],[1.]),advance,None)
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            a=start(folder)
            first=record(a,128)
            self.assertEqual(int(first[0]),128)
            new,observations=advance(first,None)
            a.confirm(new,*observations)
            self.assertTrue(a.proof())
            record(a,256)
            resumed=start(folder)
            s=resumed.begin(state(0))
            np.testing.assert_array_equal(s[1].fields["v"],np.arange(4)+256)
            np.testing.assert_array_equal(np.concatenate(resumed.prefix[0]),np.arange(256))
            self.assertEqual(int(s[1].detector_states["m"]),-256)
            self.assertEqual(resumed.timer.step_calls,256)
            with self.assertRaises(ValueError):
                start(folder,"different")
            (folder/"window-128.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                start(folder)
        with TemporaryDirectory() as temp:
            b=start(Path(temp))
            first=record(b,128)
            new,observations=advance(first,None)
            with self.assertRaisesRegex(ValueError,"equivalence"):
                b.confirm(new,observations[0]+1,observations[1])

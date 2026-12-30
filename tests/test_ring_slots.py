import json
from pathlib import Path
import unittest

import numpy as np

from scripts import measure_ring_slots as slots


class SlotTests(unittest.TestCase):
    def test_all_preflight_pairs_are_disjoint(self):
        sha=slots.box.obs.sha
        data=json.loads(slots.PINS.read_bytes())
        self.assertEqual(data["protocol"],sha(slots.PLAN))
        self.assertEqual(data["worker"],sha(Path(slots.__file__)))
        self.assertEqual(len(data),14)
        for m in (24,28):
            for w in (250,500):
                rows=[data[f'r{m}-{d}-{w}'] for d in ('west','east','both')]
                for key in ("diagonals","edges"):
                    self.assertTrue(all(a+b==c and min(a,b)>0 for a,b,c in zip(
                        *(r[key] for r in rows),strict=True)))
                for key in ("material","links"):
                    self.assertEqual(len({r[key] for r in rows}),3)

    def test_retained_principal_operator(self):
        # Independent full matrices at one layer using actual Yee offsets.
        nx,ny,nz=15,24,1
        g=dict(shape=[nx,ny,nz],ring_x_shift_cells=.5,resolution=4,pml=1)
        offsets=((0,0),(1,0),(0,-1),(1,-1))
        inv=np.zeros((9,nx,ny,nz))
        inv[[0,4,8]]=1.
        inv[0::4,2:4,18:22,:]=.75
        inv[0::4,13:14,18:22,:]=.75
        links=np.zeros((4,nx,ny,nz))
        links[:,2,19:23]=.01
        links[:,12:14,19:23]=-.01
        def matrix(a,edges):
            mat=np.diag(a[0::4].ravel())
            for k,(dx,dy) in enumerate(offsets):
                for x,y in zip(*np.nonzero(edges[k,:,:,0]),strict=True):
                    i,j=x*ny+y,(nx+x+dx)*ny+y+dy
                    mat[i,j]=mat[j,i]=edges[k,x,y,0]
            return mat
        before=matrix(inv,links)
        for leg in ("west","east","both"):
            a,edge=inv.copy(),links.copy()
            slots.restrict(g,a,edge,leg+"-250",offsets)
            expected=before.copy()
            for i in range(3):
                for x in range(nx):
                    pos=(x+.5*(i==0)-8)/4
                    if (pos<-1 and leg!="east") or (pos>1 and leg!="west"):
                        j=(i*nx+x)*ny+20
                        expected[j,:]=0
                        expected[:,j]=0
                        expected[j,j]=1.
            np.testing.assert_array_equal(expected,matrix(a,edge))
        links[1,-1,4]=.01
        with self.assertRaisesRegex(ValueError,"wrapping"):
            slots.restrict(g,inv,links,"west-250",offsets)

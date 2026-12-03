"""Independent grcwa and transfer-matrix controls for the normal-incidence 2D-periodic Meep study."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np

from backend.vector_periodic_cell import example, validated


def rcwa(spec, requested_orders, grid):
    import grcwa
    validated(spec)
    period, wave, h = (spec[k] for k in ('period_um','wavelength_um','height_um'))
    obj=grcwa.obj(requested_orders,[period,0],[0,period],1/wave,0,0,verbose=0)
    obj.Add_LayerUniform(0.,1.)
    patterned=spec['structure']=='post'
    if patterned:
        obj.Add_LayerGrid(h,grid,grid)
    else:
        obj.Add_LayerUniform(h,1. if spec['structure']=='empty' else spec['index']**2)
    obj.Add_LayerUniform(0.,1.)
    obj.Init_Setup()
    if patterned:
        coords=(np.arange(grid)+.5)*period/grid-period/2
        x,y=np.meshgrid(coords,coords,indexing='ij')
        a=math.radians(spec['rotation_deg'])
        u=x*math.cos(a)+y*math.sin(a)
        v=-x*math.sin(a)+y*math.cos(a)
        within=(abs(u)<=spec['width_um']/2)&(abs(v)<=spec['length_um']/2)
        obj.GridLayer_geteps(np.where(within,spec['index']**2,1.).ravel())
    G=np.asarray(obj.G)
    zero=np.flatnonzero(np.all(G==0,axis=1)).item()
    t=np.empty((2,2),complex)
    r=np.empty_like(t)
    powers=[]
    for j in range(2):
        obj.MakeExcitationPlanewave(int(j==0),0.,int(j==1),0.)
        start=obj.Solve_FieldFourier(0,0)[0]
        end=obj.Solve_FieldFourier(2,0)[0]
        r[:,j]=[start[i][zero]-int(j==i) for i in range(2)]
        t[:,j]=[end[i][zero]*np.exp(-2j*np.pi*h/wave) for i in range(2)]
        rr,tt=obj.RT_Solve(normalize=1)
        powers.append([float(rr),float(tt)])
    return dict(t=pack(t),r=pack(r),energy_by_incident=power_sums(r,t),rcwa_total_reflection_transmission=powers,
                requested_orders=requested_orders,actual_orders=obj.nG,raster=grid)


def uniform_film(spec):
    n=spec['index']
    phi=2*np.pi*n*spec['height_um']/spec['wavelength_um']
    b=(1-n)/(1+n)
    d=1-b*b*np.exp(2j*phi)
    amp_t=(1-b*b)*np.exp(1j*phi)/d*np.exp(-1j*phi/n)
    amp_r=b*(1-np.exp(2j*phi))/d
    return dict(t=pack(np.eye(2)*amp_t),r=pack(np.eye(2)*amp_r))


def pack(m):
    return np.stack([m.real,m.imag],axis=-1).tolist()


def unpack(record,k):
    a=np.asarray(record[k])
    return a[...,0]+1j*a[...,1]


def power_sums(r,t):
    return np.sum(abs(r)**2+abs(t)**2,axis=0).tolist()


def compare(a,b):
    return {k:float(np.max(abs(unpack(a,k)-unpack(b,k)))) for k in ('r','t')}


def run_reference(out):
    started=time.monotonic()
    table={}
    for name,kind,rotation in [('positive','post',30),('negative','post',-30),('aligned','post',0),('film','film',0),('empty','empty',0)]:
        spec=dict(example(),structure=kind,rotation_deg=rotation)
        table[name]={f'{orders}-{grid}':rcwa(spec,orders,grid)
                     for orders in (51,101) for grid in (96,192)}
    result=dict(schema='isophotonix-reference-vector-cell-v1',solver='grcwa',version=version('grcwa'),
                backend='NumPy CPU',analytic_film=uniform_film(example()),cases=table,elapsed_s=time.monotonic()-started)
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run_reference(parser.parse_args().output)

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


def assess(root):
    limits=json.loads((Path(__file__).resolve().parents[1]/'docs/verification/vector-periodic-cell-protocol.json').read_bytes())['limits']
    ref=json.loads((root/'grcwa.json').read_bytes())
    records={}
    cases=('positive','negative','aligned','film','empty')
    for name in cases:
        records[name]={r:json.loads((root/f'{name}-r{r}-result.json').read_bytes()) for r in (25,50)}
    checks=[]
    def upper(label,value,limit):
        checks.append(dict(check=label,value=float(value),limit=float(limit),passed=bool(value<=limit)))
    sign=np.diag([1.,-1.])
    for name in cases:
        coarse,fine=records[name][25],records[name][50]
        for k,v in compare(coarse,fine).items():upper(name+' time-domain mesh '+k,v,limits['mesh_change_complex'])
        reference=ref['cases'][name]
        for a,b,label in [('51-192','101-192','Fourier order'),('101-96','101-192','raster')]:
            for k,v in compare(reference[a],reference[b]).items():
                upper(name+' '+label+' '+k,v,limits['mesh_change_complex'])
        for k,v in compare(fine,reference['101-192']).items():
            upper(name+' independent '+k,v,limits['fine_cross_method_complex'])
        for r,row in records[name].items():
            upper(f'{name} r{r} late field',max(s['late_field_change_over_incident'] for s in row['stages']),.001)
            upper(f'{name} r{r} energy',max(abs(np.array(row['zero_order_power_sum'])-1)),limits['lossless_energy'])
            for k in ('r','t'):
                m=unpack(row,k)
                upper(f'{name} r{r} reciprocity '+k,abs(m-m.T).max(),limits['reciprocity_transposed_complex'])
                if name in ('aligned','film','empty'):
                    upper(f'{name} r{r} forbidden cross '+k,abs(m-np.diag(np.diag(m))).max(),limits['symmetry_forbidden_cross_amplitude'])
                if name=='positive':
                    upper(f'r{r} mirror sign '+k,abs(unpack(records['negative'][r],k)-sign@m@sign).max(),limits['mirror_cross_sign_complex'])
                if name=='film':
                    upper(f'r{r} analytic film '+k,abs(m-unpack(ref['analytic_film'],k)).max(),limits['analytic_uniform_complex'])
    cross=float(abs(unpack(records['positive'][50],'t')[1,0]))
    checks.append(dict(check='demonstrated transmitted cross amplitude',value=cross,minimum=limits['minimum_demonstrated_cross_amplitude'],passed=cross>=limits['minimum_demonstrated_cross_amplitude']))
    return dict(schema='isophotonix-vector-periodic-qualification-v1',protocol='vector-periodic-cell-protocol.json',
                limits=limits,qualification='pass' if all(c['passed'] for c in checks) else 'fail',checks=checks,
                methods={'time_domain':records['positive'][50]['version'],'Fourier_modal':ref['version']},
                fine_rotated_response=records['positive'][50],analytic_film=ref['analytic_film'],
                actual_Fourier_orders=[ref['cases']['positive'][k]['actual_orders'] for k in ['51-192','101-192']],
                total_Meep_worker_elapsed_s=sum(row['elapsed_s'] for group in records.values() for row in group.values()),
                Fourier_worker_elapsed_s=ref['elapsed_s'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--assess',type=Path,help='score all stored native and Fourier-modal records against the frozen protocol')
    parser.add_argument('--studio-replay',nargs=3,metavar=('BROWSER_JSON','ORIGINAL_JOB','EXECUTED_EXPORT'),type=Path,
                        help='verify the browser, original native job and both executed exports')
    args=parser.parse_args()
    if args.assess:
        result=assess(args.assess)
        if args.studio_replay:
            from scripts.verify_vector_cell_replay import verify
            result['project_replay']=verify(*args.studio_replay)
        with args.output.open('x') as f:json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    elif args.studio_replay:parser.error('--studio-replay requires --assess')
    else:run_reference(args.output)

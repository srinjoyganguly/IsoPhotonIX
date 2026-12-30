"""Test whether an explicit interface tensor and a centred search recover the native modes."""
import gzip
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts import score_tidy_strip_si30 as review
from scripts import score_strip_si30 as baseline
from scripts import strip_si30 as s
from scripts.tidy_strip_si30 import edges

PLAN=s.RULE.with_name('strip-si30-tensor-protocol.json')
PIN='aeaa59c36e9cdbb1bd817ae90559371cdaab4c8b83588b9584528bd243e0abbf'


def fractions(nodes,half,face):
    mid=(nodes[1:]+nodes[:-1])*.5
    edges=nodes if half else np.r_[mid[-1]-2.4,mid]
    length=np.maximum(0.,np.minimum(edges[1:],face)-np.maximum(edges[:-1],-face))
    return mid if half else nodes[:-1],length/np.diff(edges),np.diff(edges)


def solve(r,nm,n,k,target):
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    from scipy.interpolate import RegularGridInterpolator
    y,z=edges(r,.25),edges(r,.11)
    bg=1.44**2
    core=complex(n,k)**2
    f=td.C_0*1000/nm
    tensors={}
    checks={}
    for j,key in enumerate('xyz'):
        cy,b,dy=fractions(y,j==1,.25)
        cz,c,dz=fractions(z,j==2,.11)
        b=b[:,None]
        area=float(((b*dy[:,None])*(c*dz)).sum())
        if abs(area-.11)>1e-12:
            raise ValueError('Changed cross-section')
        if j==0:
            eps=bg+b*c*(core-bg)
        else:
            normal,tangent=(b,c) if j==1 else (c,b)
            eps=bg+tangent*(1/(normal/core+(1-normal)/bg)-bg)
        field=td.SpatialDataArray(eps[None],coords=dict(x=[0.],y=cy,z=cz))
        tensors[key*2]=td.CustomMedium.from_eps_raw(field,freq=f,interp_method='nearest')
        checks['E'+key]=(eps,cy,cz,area)
    fill=td.Structure(geometry=td.Box(size=(td.inf,)*3),medium=td.CustomAnisotropicMedium(**tensors))
    sim=td.Simulation(size=(.2,2.4,2.4),run_time=1e-12,medium=td.Medium(permittivity=bg),structures=[fill],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05),grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    layers=int(np.ceil(.18*r-1e-10))
    op=ModeSolver(simulation=sim,plane=td.Box(size=(0.,2.4,2.4)),freqs=[f],
        mode_spec=td.ModeSpec(num_modes=2,target_neff=target,precision='double',num_pml=(layers,layers)))
    grid=op._solver_grid
    for axis,ref in zip('yz',(y,z)):
        np.testing.assert_allclose(getattr(grid.boundaries,axis),ref,atol=1e-12,rtol=0)
        np.testing.assert_allclose(ref[[layers,-1-layers]],[-1.02,1.02],atol=1e-12,rtol=0)
    audit=[]
    for key,(eps,cy,cz,area) in checks.items():
        a=sim.epsilon_on_grid(grid,key,f).isel(x=0).transpose('y','z')
        for actual,expect in ((a.y.values,cy),(a.z.values,cz)):
            np.testing.assert_allclose(actual,expect,atol=1e-12,rtol=0)
        delta=float(np.max(abs(a.values-eps)))
        if not delta<=2e-5:
            raise ValueError('Changed tensor')
        audit.append([area,delta])
    data=op.solve()
    points=np.stack(np.meshgrid(np.linspace(-1,1,81),np.linspace(-.6,.6,49),indexing='ij'),axis=-1)
    def sample(key,i):
        a=getattr(data,key).isel(f=0,x=0,mode_index=i).transpose('y','z')
        return RegularGridInterpolator((a.y.values,a.z.values),a.values)(points)
    eh=np.array([[sample(c,i) for c in ('Ey','Ez','Hy','Hz')] for i in (0,1)])
    idx=data.n_complex.values.ravel()
    return dict(tensors=audit,neff=[[x.real,x.imag] for x in idx]),eh


def control(ref,home,arm,acquire):
    if arm not in ('core','pair') or s.sha(PLAN)!=PIN:
        raise ValueError('Unknown protocol')
    cfg=json.loads(PLAN.read_bytes())
    binary=PLAN.with_name('strip-si30-tidy.json.gz')
    if any(s.sha(p)!=h for p,h in cfg['pins'].items()) or s.sha(binary)!=cfg['binary_result']:
        raise ValueError('Baseline mismatch')
    base=baseline.score(ref)
    if s.sha(s.RULE.with_name('strip-si30.json.gz'))!=json.loads(review.sdk.PLAN.read_bytes())['native_report_sha256']:
        raise ValueError('Changed native report')
    old=json.loads(gzip.decompress(binary.read_bytes()))
    if base['checkpoints']!=json.loads(gzip.decompress(s.RULE.with_name('strip-si30.json.gz').read_bytes()))['checkpoints']:
        raise ValueError('Different local measurements')
    native=baseline.read_cases(ref)
    if acquire:
        import tidy3d as td
        if td.__version__!='2.11.2' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise ValueError('CPU Tidy3D 2.11.2 only')
        home.mkdir(exist_ok=True)
    groups={810:{},830:{}}
    hashes=[]
    errors=[]
    for nm,src,n,ks in s.inputs():
        for r in (80,100):
            g=1 if r==80 else 2
            target=n if arm=='core' else sum(native[nm,q,src,g][1][0]['neff'] for q in s.SECTORS)/2
            for i,k in enumerate(ks):
                tag=f'{nm}-{src}-{r}-{i}'
                rec=home/(tag+'.json')
                path=home/(tag+'.npy')
                spec=[PIN,s.sha(__file__),arm,r,nm,src,n,k,target,'2.11.2']
                if acquire and not rec.exists():
                    t=perf_counter()
                    result,eh=solve(r,nm,n,k,target)
                    with path.open('xb') as f:
                        np.save(f,eh,allow_pickle=False)
                    with rec.open('x') as f:
                        json.dump(dict(spec=spec,fields=s.sha(path),**result),f,allow_nan=False)
                    print(arm,tag,perf_counter()-t,resource.getrusage(0).ru_maxrss,flush=True)
                row=json.loads(rec.read_bytes())
                if (row['spec']!=spec or row['fields']!=s.sha(path) or len(row['tensors'])!=3 or
                    any(not (abs(a-.11)<=1e-12 and 0<=d<=2e-5) for a,d in row['tensors'])):
                    raise ValueError('Invalid samples')
                errors.extend(d for a,d in row['tensors'])
                idx=np.array([complex(*v) for v in row['neff']])
                fields=np.load(path,allow_pickle=False)
                if fields.shape!=(2,4,81,49) or idx.shape!=(2,) or not np.isfinite(idx).all():
                    raise ValueError('Incomplete pair')
                hashes.append(s.sha(rec))
                groups[nm][src,r,i]=(idx,fields)
    results={}
    for n,values in groups.items():
        row=review.study(n,values,base['results'],native)
        now=row['worst_and_pass'].get('index')
        before=old['results'][str(n)]['worst_and_pass']['index'][0]
        row['index_improved']=bool(now and now[1] and now[0]<before)
        print(n,row['eligible'],row['worst_and_pass'])
        results[n]=row
    return dict(arm=arm,plan=PIN,worker=s.sha(__file__),maximum_tensor_error=max(errors),
                checkpoints=hashes,results=results)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('ref','home','out'):
        p.add_argument(key,type=Path)
    p.add_argument('arm',choices=('core','pair'))
    p.add_argument('--acquire',action='store_true')
    args=p.parse_args()
    s.save(args.out,control(args.ref,args.home,args.arm,args.acquire))

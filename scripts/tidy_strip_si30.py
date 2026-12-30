"""Native Tidy3D local CPU two-mode reference, without cloud execution."""
from pathlib import Path
import json
import os
import resource
import sys
from time import perf_counter

import numpy as np

from scripts import strip_si30 as strip

PLAN=strip.RULE.with_name('strip-si30-tidy-protocol.json')
PIN='a43640fa900e1df327a07bde9a2a153b97778f8fba8637adc7e424346f8f375b'


def edges(r,face):
    q=[0.]
    for end in (face,1.02,1.20):
        count=int(np.ceil((end-q[-1])*r-1e-10))
        q.extend(np.linspace(q[-1],end,count+1)[1:])
    return np.r_[-np.array(q[1:])[::-1],q]


def solve(r,nm,n,k):
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    from scipy.interpolate import RegularGridInterpolator
    y,z=edges(r,.25),edges(r,.11)
    f=td.C_0*1000/nm
    med=td.Medium.from_nk(n=n,k=k,freq=f)
    core=complex(n,k)**2
    if abs(complex(med.eps_model(f))-core)>1e-10:
        raise ValueError('Material')
    sim=td.Simulation(size=(.2,2.4,2.4),run_time=1e-12,medium=td.Medium(permittivity=1.44**2),
        structures=[td.Structure(geometry=td.Box(size=(td.inf,.5,.22)),medium=med)],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05),grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    layers=int(np.ceil(.18*r-1e-10))
    solver=ModeSolver(simulation=sim,plane=td.Box(size=(0.,2.4,2.4)),freqs=[f],
        mode_spec=td.ModeSpec(num_modes=2,target_neff=n,precision='double',num_pml=(layers,layers)))
    grid=solver._solver_grid
    for axis,ref in zip(('y','z'),(y,z)):
        points=np.array(getattr(grid.boundaries,axis))
        np.testing.assert_allclose(points,ref,atol=1e-12,rtol=0)
        np.testing.assert_allclose(points[[layers,-1-layers]],[-1.02,1.02],atol=1e-12,rtol=0)
    def widths(x):
        return np.gradient(x.values)
    areas=[]
    for key in ('Ex','Ey','Ez'):
        a=sim.epsilon_on_grid(grid,key,f).isel(x=0).transpose('y','z')
        mask=abs(a.values-core)<2e-5
        if not mask.any() or not np.all(mask|(abs(a.values-1.44**2)<2e-5)):
            raise ValueError('Unrecognized material sampling')
        areas.append(float((widths(a.y)[:,None]*widths(a.z)[None,:])[mask].sum()))
    result=solver.solve()
    idx=result.n_complex.values.ravel()
    coord=np.stack(np.meshgrid(np.linspace(-1,1,81),np.linspace(-.6,.6,49),indexing='ij'),axis=-1)
    def at(key,i):
        a=getattr(result,key).isel(f=0,x=0,mode_index=i).transpose('y','z')
        return RegularGridInterpolator((a.y.values,a.z.values),a.values)(coord)
    eh=np.array([[at(c,i) for c in ('Ey','Ez','Hy','Hz')] for i in (0,1)])
    if len(idx)!=2 or not np.isfinite(idx).all() or not np.isfinite(eh).all():
        raise ValueError('Incomplete field')
    return dict(shape=[len(y)-1,len(z)-1],layers=layers,areas=areas,
                neff=[[v.real,v.imag] for v in idx]),eh


def acquire(path):
    import tidy3d as td
    if td.__version__!='2.11.2' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use Tidy3D 2.11.2 on CPU')
    if strip.sha(PLAN)!=PIN or strip.sha(strip.__file__)!=json.loads(PLAN.read_bytes())['native_worker']:
        raise ValueError('Changed protocol')
    path.mkdir(exist_ok=True)
    for nm,src,n,ks in strip.inputs():
        for r in (80,100):
            for i,k in enumerate(ks):
                spec=dict(source=strip.sha(__file__),plan=PIN,version=td.__version__,r=r,nm=nm,src=src,n=n,k=k)
                tag=f'{nm}-{src}-{r}-{i}'
                p=path/(tag+'.json')
                samples=path/(tag+'.npy')
                if not p.exists():
                    t=perf_counter()
                    row,eh=solve(r,nm,n,k)
                    with samples.open('xb') as f:
                        np.save(f,eh,allow_pickle=False)
                    with p.open('x') as f:
                        json.dump(dict(spec=spec,fields=strip.sha(samples),**row),f,allow_nan=False)
                    print(tag,perf_counter()-t,resource.getrusage(0).ru_maxrss,flush=True)
                rec=json.loads(p.read_bytes())
                if rec['fields']!=strip.sha(samples) or rec['spec']!=spec:
                    raise ValueError('Changed SDK receipt')


if __name__=='__main__':
    acquire(Path(sys.argv[1]))

"""Straight TE slab control for the registered axial grating grids."""
from contextlib import nullcontext
from pathlib import Path
import argparse
import json

import numpy as np

from scripts.finite_grating_metric_grid import permittivity_planes
from scripts.finite_metric_admission import ResourceMonitor, free_gpu
from scripts.gpu_timing import StageTiming
from scripts.metric_etch_refinement import DT, courant
from scripts.metric_native_checkpoint import durable_json, sha, write_arrays

ROOT=Path("datasets/finite-fiber-qualification/rectilinear").resolve()
BASE=Path("docs/verification/finite-fiber-straight")
PLAN=Path(str(BASE)+"-protocol.json")
FORECAST=Path(str(BASE)+"-forecast.json")
WAVES=np.arange(1500,1601,25)
N=26000


def setup(nm):
    parent={40:"collection/upper-wide",30:"axial30/taper-inner-30nm"}[nm]
    md=ROOT/parent/"native/tidy3d-mirror-y-20nm-device-run-gpu.json"
    raw=md.with_suffix(".npz")
    if (sha(md)!=json.loads(PLAN.read_bytes())["archive"][int(nm==30)]
            or sha(raw)!=json.loads(md.read_bytes())["raw_sha256"]):
        raise ValueError("Changed taper archive")
    with np.load(raw) as ar:
        x,z=ar["edges_x_um"],ar["edges_z_um"]
    a,b=(np.argmin(abs(x-t)) for t in (-49,-13))
    x=np.r_[x[a]+.04*np.arange(-600,0),x[a:b+1],x[b]+.04*np.arange(1,1351)]
    ref=(np.array([-25.1,-25.,-24.9]),np.array([0.,.05,.1]),z)
    inv=np.array([[p[0,0] for p in permittivity_planes(ref,k)] for k in range(3)])
    return x,z,inv,np.array([550,len(x)-1301])


def mode(z,inv,nm):
    """Mass-lumped FEM. Exclude the substrate and clamp both remote endpoints."""
    w=2*np.pi*.299792458*.036/(nm/1000)
    q=2*np.sin(.5*w)/(.299792458*.036)
    sel=np.where((z[:-1]>=-1.45)&(z[:-1]<=1.71))[0]
    h=np.diff(z[sel])
    d=np.diff(np.eye(len(sel)),axis=0)[:,1:-1]
    mass=(h[:-1]+h[1:])/2
    nodes=sel[1:-1]
    mat=np.diag(q*q*mass/inv[1,nodes])-d.T@(d/h[:,None])
    eig,u=np.linalg.eigh(mat/np.sqrt(np.outer(mass,mass)))
    f=np.zeros(len(z)-1)
    f[nodes]=u[:,-1]/np.sqrt(mass)
    f*=np.sign(f[np.argmax(abs(f))])
    return w,np.sqrt(eig[-1]),f


def transfer(x,beta):
    # March from a left-going outgoing wave, matching dual-cell flux at each node.
    h=np.diff(x)
    u,v=1.,np.exp(-2j*np.arcsin(.5*h[0]*beta))
    for left,right in zip(h[:-1],h[1:]):
        u,v=v,v+right*((v-u)/left-.5*beta**2*(left+right)*v)
    return 1/v


def forecast(nm):
    x,z,inv,(a,b)=setup(nm)
    t=[transfer(x[a:b+1],mode(z,inv,w)[1]) for w in WAVES]
    return np.stack([np.angle(t),np.abs(t)]).round(9).tolist()


def run(nm,gpu):
    import fdtdx
    import jax
    import jax.numpy as jnp
    from fdtdx.fdtd.forward import forward
    from scripts.run_metric_transverse import overlay
    overlay(ROOT)
    backend="gpu" if gpu else "cpu"
    target=jax.devices(backend)[0]
    if target.platform!=backend or (gpu and "NVIDIA" not in target.device_kind):
        raise RuntimeError("Placement failure")
    timer=StageTiming(target)
    x,z,inv,sites=setup(nm)
    _,beta,f=mode(z,inv,1550)
    r=x[:-1]-x[-1351]-14
    eye=(np.cos(50*np.arcsin(.02*beta)*r)*np.exp(-r*r/8))[:,None,None]*f
    axes=(x,np.array([0.,.03]),z)
    shape=tuple(len(a)-1 for a in axes)
    edges={k+"_edges":jax.device_put((a*1e-6).astype("f"),target)
           for k,a in zip("xyz",axes)}
    grid=fdtdx.RectilinearGrid(**edges)
    cfg=fdtdx.SimulationConfig(time=N*DT,grid=grid,backend=backend,courant_factor=courant(grid),dtype=jnp.float32)
    domain=fdtdx.SimulationVolume(name="domain",partial_grid_shape=shape,material=fdtdx.Material(permittivity=1.))
    bc=fdtdx.BoundaryConfig(thickness_grid_minx=40,thickness_grid_maxx=40,
        thickness_grid_minz=9,thickness_grid_maxz=9,boundary_type_miny="periodic",boundary_type_maxy="periodic")
    bounds,cons=fdtdx.boundary_objects_from_config(bc,domain)
    key=jax.random.PRNGKey(0)
    obj,arr,p,cfg,_=fdtdx.place_objects(object_list=[domain,*bounds.values()],config=cfg,constraints=list(cons),key=key)
    for i,a in enumerate(edges.values()):
        np.testing.assert_array_equal(cfg.resolved_grid.edges(i),a)
    mat=jnp.broadcast_to(inv[:,None,None,:],(3,*shape))
    arr,obj,_=fdtdx.apply_params(arr.aset("inv_permittivities",mat),obj,p,key)
    np.testing.assert_array_equal(arr.inv_permittivities,mat)
    arr=arr.aset("fields",arr.fields.aset("E",arr.fields.E.at[1].set(eye.astype("f"))))
    if cfg.time_step_duration!=DT or arr.fields.E.device!=target or cfg.backend!=backend:
        raise ValueError("Clock or target changed")
    def step(state,_):
        state=forward(state,cfg,obj,key,False,False,True)
        fields=state[1].fields
        return state,jnp.stack([fields.E[1,sites,0],fields.H[2,sites,0]])
    count=N if gpu else 3
    init=(jnp.array(0,dtype=jnp.int32),arr)
    with timer.compile():
        execute=jax.jit(lambda s:jax.lax.scan(step,s,None,length=count)).lower(init).compile()
    mem=execute.memory_analysis()
    need=mem.argument_size_in_bytes+mem.temp_size_in_bytes+mem.output_size_in_bytes
    if gpu and free_gpu()["free_mib"]*2**20<need+2**30:
        raise MemoryError("Insufficient step headroom")
    timer.begin_steps()
    try:
        with timer.step():
            (i,_),tr=jax.block_until_ready(execute(init))
    finally:
        timer.end_steps()
    if int(i)!=count or tr.device!=target or not np.isfinite(tr).all():
        raise ValueError("Native execution failure")
    meta=timer.report(shape=shape,steps=count,dt_seconds=DT,spacing_um=min(np.diff(a).min() for a in axes),pml_cells=[40,0,9])
    meta.update(xla_bytes=need,jax=jax.__version__,fdtdx="0.6.3",forecast=sha(FORECAST))
    return meta,dict(x=x,y=axes[1],z=z,sites=sites,inv=inv,tr=np.array(tr),Ey0=eye.astype("f"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["predict","cpu","gpu"])
    parser.add_argument("nm",type=int,choices=[40,30],nargs="?")
    args=parser.parse_args()
    record=dict(protocol=sha(PLAN),worker=sha(Path(__file__)),wave_nm=WAVES.tolist(),
                phase_modulus={str(m):forecast(m) for m in (40,30)})
    if args.action=="predict":
        print(json.dumps(record,allow_nan=False))
        return
    if record!=json.loads(FORECAST.read_bytes()) or not args.nm:
        raise ValueError("Require frozen forecast and explicit mesh")
    gpu=args.action=="gpu"
    from backend.solver_environment import native_gpu_lock
    with native_gpu_lock() if gpu else nullcontext():
        if gpu and free_gpu()["free_mib"]<3072:
            raise MemoryError("Require 3 GiB free")
        folder=ROOT/"straight"/str(args.nm)
        if gpu:
            folder.mkdir(parents=True)
        with ResourceMonitor() if gpu else nullcontext() as monitor:
            info,data=run(args.nm,gpu)
        if gpu:
            info.update(board=monitor.result(),raw=write_arrays(folder/"fields.npz",data,True))
            durable_json(folder/"receipt.json",info)
        print(info)


if __name__=="__main__":
    main()

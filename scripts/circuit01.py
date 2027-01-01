"""Conforming strip and paired-guide propagation at fixed optical frequency.

Coordinates in µm. Exp(i beta x - i omega t), c=1. In the mass-normalised
curl the transverse derivative blocks are A and B and the axial block is
beta*J. Eliminating both longitudinal fields leaves

    beta J e = (omega I - B Bᵀ/omega) h
    beta Jᵀh = (omega I - AᵀA/omega) e.

J is a signed scaled permutation. A J^-1 B vanishes by curl grad = 0.
Compute the sparse beta² operator after cancelling this term analytically,
then reconstruct the longitudinal electric field for independent checks.
"""
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scripts import bend01 as b, propagate_rail as rail

c = b.c
PLAN = b.PLAN.with_name("circuit01-conforming-protocol.json")
PIN = "683d4a50e16b4e7f1382d1418fa3a0aae3bc0c6784746fd37009dd92937c9938"
ROOT = b.ROOT/"conforming"
WIDTHS = (.5,.477,.523)
LAYERS = (40,56,72)
BOXES = ([7,4],[8,5])
FEM = ([14,4,True],[22,4,True],[22,4,False],[22,5,False])


def cases():
    if c.sha(PLAN)!=PIN:
        raise ValueError("Different control")
    for p,h in c.read(PLAN)["sha256"].items():
        if c.sha(Path(p))!=h:
            raise ValueError(p)
    waves = [1/(1/1.55+d) for d in (-.02,0.,.02)]
    common = list(product(WIDTHS,waves,(False,True)))
    return dict(y=[[None,1.55,False,n,[.6,1.2],0] for n in LAYERS]+
        [[*args,n,box,q] for args,n,box,q in product(common,LAYERS,BOXES,(0,.25,.5,.75))],
        f=[[*args,*test] for args,test in product(common,FEM)])


def mirror(y,n):
    if y[0]<=0 or n<1:
        raise ValueError("Nonpositive gap")
    return np.r_[-y[::-1],(2*np.arange(1,n)-n)*(y[0]/n),y]


def geometry(w,pair,n,box,q):
    if not pair:
        return rail.geometry(n,w,box,q)
    y = rail.axis(w,box[0],round(4*n*w),.312)[0]
    y = mirror(y[y>=.312-w/2],round(4*n*(.624-w)))
    z,vertical = rail.axis(.25,box[1],n,q/48)
    inside = abs(abs((y[:-1]+y[1:])/2)-.312)<w/2
    core = inside[:,None]&vertical
    if abs(np.outer(np.diff(y),np.diff(z))[core].sum()-.5*w)>1e-12:
        raise ValueError("Paired silicon area")
    return y,z,np.where(core,3.48**2,1.45**2)


def pencil(y,z,eps,wavelength,dual_mass=None):
    from scipy.sparse import diags
    curl,mass,area = rail.operator(y,z,eps,1/(2*np.pi))
    if dual_mass is not None:
        if dual_mass.shape!=mass.shape or not np.isfinite(dual_mass).all() or min(dual_mass)<=0:
            raise ValueError("Invalid integrated permittivity")
        mass = dual_mass
    d = diags(np.sqrt(area))@curl@diags(1/np.sqrt(mass))
    m,n = eps.shape
    p,q = m*n,(m-1)*(n-1)
    a,t = d[:p,q:],d[p:,:q]
    inv = d[p:,q:].T.tocsr()
    if not np.all(np.diff(inv.indptr)==1) or len(np.unique(inv.indices))!=inv.shape[1]:
        raise ValueError("Axial permutation")
    inv.data = 1/inv.data
    g = inv@t
    omega = 2*np.pi/wavelength
    v = omega**2*diags(np.ones(inv.shape[0]))-a.T@a
    matrix = (inv@inv.T)@v-g@g.T
    def reconstruct(e,beta):
        h = inv.T@(v@e)/(beta*omega)
        return (np.vstack([t.T@h/omega,e])/np.sqrt(mass[:,None])).T
    return matrix,reconstruct


def fixed(y,z,eps,wavelength,count):
    from scipy.sparse.linalg import eigs
    matrix,reconstruct = pencil(y,z,eps,wavelength)
    omega = 2*np.pi/wavelength
    start = np.random.default_rng(351).standard_normal(matrix.shape[0])
    lam,u = eigs(matrix.tocsc(),k=count,sigma=(3.475*omega)**2,tol=1e-12,v0=start,ncv=14)
    if max(abs(lam.imag))>1e-10 or np.max(abs(u.imag))>1e-10 or not np.all(lam.real>0):
        raise ValueError("Complex or nonpropagating mode")
    order = np.argsort(-lam.real)
    beta = np.sqrt(lam.real[order])
    e = u.real[:,order]
    return beta/omega,reconstruct(e,beta)


def yee(path,w,wave,pair,n,box,q):
    y,z,eps = geometry(w,pair,n,box,q)
    indices,field = fixed(y,z,eps,wave,1+pair)
    with path.open("xb") as f:
        np.savez_compressed(f,y=y,z=z,E=field)
    return dict(index=indices.tolist(),dofs=int(field.shape[1]),raw=c.sha(path))


def fem(w,wave,pair,n,span,flip):
    from scripts.check_measured_corners_fem import grid_axis,MeshTri,Basis,ElementTriP0,compute_modes
    y = grid_axis(w,span-.624*pair,round(4*n*w))
    if pair:
        y = mirror(y[y>=-w/2]+.312,round(4*n*(.624-w)))
    z = grid_axis(.25,span,n)
    mesh = MeshTri.init_tensor(y,z)
    if flip:
        mesh = MeshTri(np.stack([-mesh.p[0],mesh.p[1]]),mesh.t)
    basis = Basis(mesh,ElementTriP0(),intorder=6)
    cy,cz = mesh.p[:,mesh.t].mean(axis=1)
    inside = (abs(abs(cy)-.312*pair)<w/2)&(abs(cz)<.125)
    area = float(basis.dx[inside].sum())
    modes = compute_modes(basis,np.where(inside,3.48**2,1.45**2),wave,
                metallic_boundaries=True,n_guess=3.475,order=2,num_modes=1+pair)
    records = []
    for i,mode in enumerate(sorted(modes,key=lambda x:-x.n_eff.real)):
        neff = complex(mode.n_eff)
        (u,v),_ = mode.basis.interpolate(mode.E)
        (hy,hz),_ = mode.basis.interpolate(mode.H)
        dx = mode.basis.dx
        power = float(((u*hz.conj()-v*hy.conj()).real*dx).sum()/2)
        error = 0.
        if pair:
            a,d = [(u*dx)[inside&(sign*cy>0)].sum() for sign in (1,-1)]
            error = float(abs(a-(-1)**i*d)/max(abs(a),abs(d)))
        records.append([neff.real,abs(neff.imag),float(mode.te_fraction),power,error])
    return dict(index=[t[0] for t in records],modes=records,area=area,dofs=int(mode.basis.N))


def stage(key,args,acquire=False):
    p = ROOT/(key+".json")
    raw = p.with_suffix(".npz")
    packages = {"numpy":"2.4.6","scipy":"1.17.1"}
    if key[0]=="f":
        packages.update({"scikit-fem":"12.0.2","femwell":"0.1.12"})
    cfg = dict(args=args,worker=c.sha(Path(__file__)),versions=packages,target="cpu",plan=PIN)
    if acquire and not p.exists():
        env = dict(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu",MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        cpu = sorted(os.sched_getaffinity(0))
        if (len(cpu)!=1 or any(os.getenv(k)!=v for k,v in env.items())
                or any(version(k)!=v for k,v in packages.items())):
            raise RuntimeError("Use the registered one-thread CPU environment")
        ROOT.mkdir(exist_ok=True,parents=True)
        start = perf_counter()
        result = fem(*args) if key[0]=="f" else yee(raw,*args)
        c.native.atomic_json(p,dict(cfg,**result,cpu=cpu,seconds=perf_counter()-start,
                                   peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        with p.with_suffix(".sha256").open("x") as f:
            f.write(c.sha(p))
    row = c.read(p)
    if (c.sha(p)!=p.with_suffix(".sha256").read_text() or len(row["cpu"])!=1
            or any(row[k]!=v for k,v in cfg.items()) or key[0]=="y" and c.sha(raw)!=row["raw"]):
        raise ValueError(p)
    return dict(row,sha=c.sha(p))


if __name__=="__main__":
    case, = sys.argv[1:]
    row = stage(case,cases()[case[0]][int(case[1:])],True)
    print(case,row["index"],row["seconds"],row["peak"],flush=True)

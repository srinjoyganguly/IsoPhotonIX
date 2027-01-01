"""Audit two reflected axial quadrature sites in each tangential flux chunk."""
from pathlib import Path
import sys

import numpy as np
from scripts import lorentz_circuit01 as l

d,b,c = l.d,l.b,l.c


def grid(mp,mon,m,x,y):
    def coords(q):
        return [q.in_direction(i) for i in (mp.X,mp.Y,mp.Z)]
    e,t = mon.E,mon.H
    pieces = []
    for i,shape in enumerate(l.chunks(m)):
        a,z,sign = (mp.Ez,mp.Hy,-2) if i<3 else (mp.Ey,mp.Hz,2)
        if (e.c!=a or t.c!=z or e.N!=t.N or e.N!=np.prod(shape)
                or e.stored_weight!=sign or t.stored_weight!=1 or e.dV0!=t.dV0
                or abs(e.dV0-1/m**2)>1e-16 or e.sqrt_dV_and_interp_weights
                or not e.include_dV_and_interp_weights or t.include_dV_and_interp_weights
                or t.sqrt_dV_and_interp_weights or e.avg2!=t.avg1 or t.avg2!=0
                or not e.avg1>e.avg2>0 or e.sn!=t.sn):
            raise ValueError("Stagger or weight")
        lo,hi = coords(e._is),coords(e.ie)
        if (lo!=coords(t._is) or hi!=coords(t.ie) or lo[:2]!=[2*m*x-1,2*m*y-2*m-1]
                or hi[:2]!=[2*m*x+1,2*m*y+2*m+1] or hi[2]-lo[2]!=2*(shape[2]-1)):
            raise ValueError((m,x,y,lo,hi))
        pieces.append([e.c,t.c,e.N,e.avg1,e.avg2,sign,e.sn,lo[2],hi[2]])
        e,t = e.next_in_dft,t.next_in_dft
    if e or t or mon.normal_direction!=mp.X:
        raise ValueError("Aperture")
    return pieces


def native(mp,m):
    from meep.simulation import FluxData
    cfg = c.model()
    inc,cols,_ = l.inputs(m)
    ix = l.permutation(m)
    # Recreate the exact empty cell and decomposition for loading monitor data.
    s = mp.Simulation(cell_size=mp.Vector3(*cfg["cell"]),resolution=m,
        sources=[mp.Source(mp.ContinuousSource(1.),mp.Ey,center=mp.Vector3())],
        symmetries=[mp.Mirror(mp.Z)],boundary_layers=[mp.PML(cfg["pml_um"])])
    s.init_sim()
    def plane(x,y):
        a = mp.FluxRegion(center=mp.Vector3(x,y),size=mp.Vector3(0,*cfg["aperture"]),direction=mp.X)
        q = s.add_flux(1/1.55,.04,3,a,decimation_factor=1)
        return q,grid(mp,q,m,x,y)
    def flux(q,e,h):
        s.load_flux_data(q,FluxData(E=e.ravel().copy(),H=h.ravel().copy()))
        data = s.get_flux_data(q)
        np.testing.assert_array_equal(data.E,e.ravel())
        np.testing.assert_array_equal(data.H,h.ravel())
        return np.asarray(mp.get_fluxes(q))
    errors = []
    def check(a,z):
        errors.append(float(np.max(abs(a-z))))
        np.testing.assert_allclose(a,z,rtol=0,atol=1e-11)
    def test(q,u,v):
        for fields in (u,v):
            check(flux(q,*fields),d.r.mutual.flux(fields))
        cut = np.arange(len(ix))<len(ix)//2
        for keep in (cut,~cut):
            arm = np.where(keep[None,:,None],u,0.)
            check(flux(q,*arm),d.r.mutual.flux(arm))
        for perm in (np.arange(len(ix)),ix):
            def product(a,t):
                e,f = a[0],np.conj(t[1,perm])
                return flux(q,e,f)+1j*flux(q,e,1j*f)
            check((product(u,v)+product(v,u))/2,l.reflected(u,v[:,perm]))
    try:
        q,layout = plane(9.5,1.25)
        test(q,inc,inc)
        for i,y in enumerate((-1.25,1.25)):
            q,other = plane(0.,y)
            if layout!=other:
                raise ValueError("Aperture mismatch")
            test(q,cols["S"][i],cols["S"][i])
            test(q,cols["1"][i],cols["3"][i])
    finally:
        s.reset_meep()
    # Independent phase diagnostic of the axial memory order. At negative kx
    # the phase decreases going from x=-dx/2 to x=+dx/2.
    first = np.flatnonzero(ix>np.arange(len(ix)))
    phases = [np.angle((a[ix[first]]*a[first].conj()).sum(axis=0)) for a in inc]
    delta = np.angle(np.exp(1j*(np.array(phases)+b.rates(m)[2]/m)))
    return dict(grid=layout,checks=len(errors),error=max(errors),phase=delta.tolist())


def review(mp,m):
    pre = l.sealed(m)
    record = native(mp,m)
    mixed,_ = d.measured(m,"13")
    H = b.old.archived(m,np.array(c.model()["frequency_per_um"]))[0]
    compact = c.read(d.h.ROOT/f"forecast{m}.json")
    def col(q):
        return np.asarray(q)@[1,1j]
    def compare(x,y):
        err = x-y
        return [d.r.compare(x[:,None],y[:,None]),c.native.as_pairs(err),float(np.sqrt(np.mean(abs(err)**2)))]
    y = mixed[:,1]
    record.update(forecast=pre,compact=compare(col(compact["s"])[:,1],y),scalar=compare(col(pre["scalar"]),y))
    for mode in ("same","mirror"):
        x = pre[mode]
        controls = compare(col(x["straight"]),H)
        score = compare(col(x["mixed"]),y)
        ok = x["valid"] and controls[0][0]==score[0][0]=="ppp" and score[-1]<min(record[k][-1] for k in ("compact","scalar"))
        record[mode] = dict(reference=controls,mixed=score,passed=bool(ok))
    return record


if __name__=="__main__":
    mp = c.solver()
    mp.verbosity(0)
    mode,*args = sys.argv[1:]
    meshes = tuple(map(int,args)) or (16,20,24)
    if mode not in ("write","check","probe") or (mode!="probe" and meshes not in ((16,20),(16,20,24))):
        raise ValueError("Expected write, check or probe")
    rows = {}
    for m in meshes:
        if mode=="probe":
            print(m,native(mp,m),flush=True)
            continue
        row = rows[m] = review(mp,m)
        print(m,row["same"]["passed"],row["mirror"]["passed"],row["mirror"]["mixed"][0],flush=True)
    if rows:
        data = b.r.b.encoded(dict(rows=rows,worker=c.sha(Path(__file__))))
        if mode=="write":
            with l.OUT.open("xb") as f:
                f.write(data)
        if data!=l.OUT.read_bytes():
            raise ValueError("Aperture audit")
        print(c.sha(l.OUT))

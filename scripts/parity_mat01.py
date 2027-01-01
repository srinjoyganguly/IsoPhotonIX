"""Measure lead parity without modal assumptions, then test the candidate modes."""
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
from scripts import odd_mat01 as odd

a,f,l,q = odd.a,odd.f,odd.l,odd.l.q
F = (.642,.673)
DX = .25


def split(u):
    """Insert even-Ey and odd-Ey axis just before the plane axis."""
    v = l.D*u[...,::-1,:]
    return .5*np.stack((u+v,u-v),axis=-5)


def power(field,w):
    direct = field[...,0,:,:]*field[...,3,:,:]
    cross = field[...,1,:,:]*field[...,2,:,:]
    return np.sum((direct-cross)*w,axis=(-1,-2))


def dot(u,v,w):
    """Area-weighted Hermitian product, grouped by E then H."""
    value = np.conjugate(u)*v*w
    return value.reshape(*value.shape[:-3],2,-1).sum(-1)


def shape(field,mode,info,w):
    c = dot(mode,field,w)
    fractions = abs(c)**2/(dot(mode,mode,w)*dot(field,field,w)).real
    expected = 2*np.pi*info[0]*info[2]*DX
    phase = np.angle(c[1]*c[0].conj()*np.exp(-1j*expected))
    result = np.vstack((fractions,phase))
    if not np.isfinite(result).all() or np.any(fractions>1+1e-12):
        raise ArithmeticError("Invalid projection")
    return result


def fits(checks):
    v = np.asarray(checks)
    return np.all(v[...,:2,:]>=.95,axis=(-1,-2)) & np.all(abs(v[...,2,:])<=.05,axis=-1)


def modes(root,r,grid):
    rows,pins,profiles = [],[],{}
    for i,(mesh,span,branch,freq) in enumerate(l.CASES):
        if r!=mesh:
            continue
        y,z,u,info,h = l.load(root,i)
        np.testing.assert_array_equal(y,grid[0]-a.Y)
        np.testing.assert_array_equal(z,grid[1])
        norm = np.linalg.norm(u.real)
        leak = np.linalg.norm(split(u[None])[1-branch])/norm
        imaginary = np.linalg.norm(u.imag)/norm
        rows.append(np.r_[info,power(u.real,grid[2]),imaginary,leak])
        pins.append(h)
        if span==4:
            profiles[branch,freq] = (u,info)
    return profiles,dict(rows=np.array(rows).reshape(3,2,3,-1),raw=pins)


def guided(results):
    v = np.array([r["rows"] for r in results])
    n,vg,w,edge,p,im,leak = np.moveaxis(v[:,1:],-1,0)
    good = ((n>1.46)&(vg>0)&(abs(w-np.array(l.FREQ))<=1e-7)&(p>0)&(im<=.01)&(leak<=.01))
    box = abs(n[:,1]-n[:,0])
    mesh = abs(n[1]-n[0])
    passed = np.all(good,axis=(0,1)) & np.all((edge[:,1]<.01)&(box<=.005)&(mesh<=.005),axis=0)
    return dict(box=box,mesh=mesh,passed=passed)


def design(t):
    angles = (2*np.pi*t[:,None])*np.array(F)
    return np.c_[np.ones(len(t)),np.cos(angles[:,0]),np.sin(angles[:,0]),
                 np.cos(angles[:,1]),np.sin(angles[:,1])]


def harmonic(t,field,w):
    """Two simultaneous real lines and one constant for all transverse traces."""
    d = design(t)
    values = field.reshape(len(t),-1)
    rhs = d.T@values
    solution = np.linalg.solve(d.T@d,rhs).reshape(5,*field.shape[1:])
    b = split(rhs.reshape(solution.shape))
    u = split(solution)
    norm = np.zeros((2,2,2))
    for i in range(0,len(t),32):
        q0 = split(field[i:i+32])
        norm += dot(q0,q0,w).sum(axis=0)
    projected = dot(u,b,w).sum(axis=0)
    remainder = 1-projected/norm
    if np.any(remainder < -1e-10) or not np.isfinite(remainder).all():
        raise ArithmeticError("Residual norm")
    return u[1::2]+1j*u[2::2],np.sqrt(np.maximum(0.,remainder))


def capture(root,r,case,grid,alt):
    folder = root/f"r{r}-{case}"
    path = folder/"run.json"
    meta = json.loads(path.read_bytes())
    ring = case in a.RING
    key = (dict(odd.stamp(r,case),pilot=odd.verified(root)) if alt else
           dict(q.metadata(root,r),case=case,resolution=r))
    key.update(steps=int((640.5 if ring else 240)*r),data=f.sha(folder/"data.npz"))
    if any(meta[k]!=v for k,v in key.items()) or len(meta["cpu"])!=1:
        raise ValueError("Unexpected acquisition")
    with np.load(folder/"data.npz") as d:
        for name,x in zip(("y","z","w"),grid):
            np.testing.assert_array_equal(d[name],x)
        rows = d["rows"]
    n = 1283 if ring else 961
    np.testing.assert_array_equal(rows[:,0],np.arange(n)/8)
    if ring and rows[:,:13].tobytes()!=a.reference(r,case).tobytes():
        raise ValueError("Different scalar data")
    if meta["resume"] is not None:
        step = meta["start"]
        matching = [p for p in folder.glob(f"{step}-*/state.json") if f.sha(p)==meta["resume"]]
        if len(matching)!=1:
            raise ValueError("Missing restart")
        checkpoint = json.loads(matching[0].read_bytes())
        prefix = {k:v for k,v in meta["parts"].items() if int(k.split("-")[0])<=step}
        if (checkpoint["step"]!=step or checkpoint["parts"]!=prefix or
                any(f.sha(matching[0].with_name(k))!=checkpoint["files"][k] for k in ("fields.h5","trace.npy"))):
            raise ValueError("Restart changed")
    elif meta["start"]!=0:
        raise ValueError("Missing start")
    pos = 0
    field = np.empty((n,2,4,len(grid[0]),len(grid[1])))
    for name,h in meta["parts"].items():
        if not re.fullmatch(r"\d+-\d+\.npy",name) or f.sha(folder/name)!=h:
            raise ValueError("Changed field")
        v = np.load(folder/name,mmap_mode="r")
        if v.shape[1:]!=field.shape[1:] or v.dtype!=float:
            raise ValueError("Changed sample layout")
        field[pos:pos+len(v)] = v
        pos += len(v)
        if int(name.split("-")[0])/(2*r)-(160 if ring else 0)!=rows[pos-1,0]:
            raise ValueError("Incomplete prefix")
    if pos!=n or not np.isfinite(field).all() or not np.isfinite(rows).all():
        raise ValueError("Incomplete data")
    return rows,field,meta.get("source"),f.sha(path)


def symmetry(field,w):
    parts,total = [],[]
    for i in range(0,len(field),32):
        v = field[i:i+32]
        parts.append(power(split(v),w))
        total.append(power(v,w))
    parts,total = np.concatenate(parts),np.concatenate(total)
    defect = np.linalg.norm(parts.sum(1)-total,axis=0)/np.linalg.norm(total,axis=0)
    if not np.all(defect<=1e-10):
        raise ArithmeticError("Unclosed signed power")
    return parts,defect


def ring(root,r,grid,profiles,case):
    rows,field,_,h = capture(root,r,case,grid,False)
    w = grid[2]
    parts,defect = symmetry(field,w)
    rates,errors,checks = [],[],[]
    for start in q.STARTS:
        cut = slice(start*8,(start+100)*8+1)
        waves,error = harmonic(rows[cut,0],field[cut],w)
        errors.append(error)
        rates.append(2*np.trapezoid(parts[cut],axis=0)/np.trapezoid(rows[cut,4]))
        checks.append([[shape(waves[i,j],*profiles[j,freq],w) for j in (0,1)]
                       for i,freq in enumerate((.64,.67))])
    return dict(trace=h,defect=defect,rates=rates,residual=errors,tests=checks,
                profiles_pass=fits(checks),residual_pass=np.max(errors,axis=(2,3))<=.15)


def pulse(root,r,grid,profiles,b,case,factor=None):
    rows,field,source,h = capture(root,r,case,grid,b)
    parts,error = symmetry(field,grid[2])
    native = np.trapezoid(rows[:,1:],axis=0)
    signed = np.trapezoid(parts,axis=0)
    fraction = signed[b]/signed.sum(axis=0)
    freq = int(case[1:])/100
    phase = np.exp(2j*np.pi*freq*rows[:,0])
    phase[[0,-1]] *= .5
    phasor = (phase@field.reshape(len(field),-1)).reshape(field.shape[1:])
    checks = shape(split(phasor)[b],*profiles[b,freq],grid[2])
    output = dict(trace=h,defect=error,native=native,signed=signed,fraction=fraction,tests=checks)
    good = np.all(fraction>=.99) and np.all(signed.sum(axis=0)>0) and np.all(native>0)
    if b:
        if source is None or abs(source[0]-freq)>1e-7 or factor is None:
            raise ValueError("Missing source or calibration")
        drift = abs(np.array([native[0]/native[1],signed[:,0].sum()/signed[:,1].sum()])-1)
        corrected = abs(factor*signed.sum(axis=0)/native-1)
        output.update(source=source,drift=drift,corrected=corrected)
        good &= source[1]>1.44 and source[2]>0 and np.all(corrected<=.05) and np.all(drift<=.05)
    output.update(passed=bool(good and fits(checks)))
    return output


def one(root,r,alternate=None):
    grid,_,_ = q.basis(root,r)
    np.testing.assert_allclose(grid[0]+grid[0][::-1],2*a.Y,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(grid[2],grid[2][::-1])
    profiles,lead = modes(root,r,grid)
    loads = [ring(root,r,grid,profiles,case) for case in a.RING]
    even = [pulse(root,r,grid,profiles,0,case) for case in a.GUIDE]
    factor = even[0]["native"]/even[0]["signed"].sum(axis=0)
    delta = np.subtract(loads[1]["rates"],loads[0]["rates"])
    odd_fraction = delta[:,1]/delta.sum(axis=1)
    result = dict(lead=lead,loads=loads,even=even,increment=delta,fraction=odd_fraction,
                  planes=abs(delta[:,1,0]/delta[:,1,1]-1))
    if alternate:
        result["odd"] = [pulse(alternate,r,grid,profiles,1,case,factor) for case in a.GUIDE]
    return result


def analyse(root,alternate):
    n = l.load(root,-1)[3][0]
    records = [one(root,r,alternate) for r in (24,32)]
    md = guided([r["lead"] for r in records])
    ratio = abs(records[0]["increment"][:,1]/records[1]["increment"][:,1]-1)
    power_ok = np.all(ratio<=.10) and all(
        np.all(r["planes"]<=.05) and np.all(r["fraction"]>=.80)
        and np.all(r["increment"][:,1]>0)
        and all(np.all(u["fraction"]>=.99) for u in r["even"]) for r in records)
    launch_ok = np.all([u["passed"] for r in records for key in ("even","odd") for u in r[key]])
    wave_ok = all(np.all(r["loads"][1][k]) for r in records for k in ("residual_pass","profiles_pass"))
    return dict(code=f.sha(__file__),launch=odd.PIN,plan=l.PIN,control=n,records=records,
                mesh=ratio,modes=md,parity_pass=bool(power_ok),launch_pass=bool(launch_ok),
                loaded_pass=wave_ok,passed=bool(power_ok and launch_ok and wave_ok and np.all(md["passed"])))


if __name__=="__main__":
    data = analyse(Path(sys.argv[1]),Path(sys.argv[2]))
    raw = json.dumps(data,allow_nan=False,separators=(",",":"),default=lambda v:v.tolist())
    with Path(sys.argv[3]).open("xb") as out:
        out.write(gzip.compress(raw.encode(),mtime=0))

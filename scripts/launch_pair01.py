"""Conditional guide-power intervals from two measured incident fields."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import check_metric_launch as single
from scripts.check_metric_launch import digest

PLAN=single.PLAN.with_name("launch-pair01.md")
CASES={single.RUNS[-1]:"2aaa5c06f34686765e7f1eae64591c56473fe275ed010d903ab9ae53566c1957",
       "sheet/sheet-wide":"f505317c7b6168adab57f1e5fd5065a52467a3d77e0c61407f59c337fd8ca2f7"}
WAVES=np.linspace(1.5,1.6,5)


def require(test,why):
    if not test:
        raise ValueError(why)


def disk(a,b,t):
    """Columns of a and t are unit, b maps each column to a complex scalar."""
    a,b,t=[np.asarray(x,dtype=complex) for x in (a,b,t)]
    if (a.ndim!=2 or t.shape!=(a.shape[0],) or b.shape!=(a.shape[1],)
            or not all(np.isfinite(x).all() for x in (a,b,t))):
        raise ValueError("Invalid measured vectors")
    q,r=np.linalg.qr(a,mode="reduced")
    k=np.linalg.cond(r)
    require(r.shape[0]==len(b) and k<=1.e6,"dependent illuminations")
    np.testing.assert_allclose(np.linalg.norm(a,axis=0),1.,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(np.linalg.norm(t),1.,atol=1.e-11,rtol=0)
    u=np.linalg.solve(r.T,b)
    power=np.vdot(u,u).real
    require(0<=power<=1,"not a passive row")
    v=q.conj().T@t
    residual=t-q@v
    d=np.linalg.norm(residual)
    c=u@v
    radius=d*np.sqrt(1-power)
    # Reconstruct the two extremal passive rows, including the complex phases.
    same=np.array([c-radius*np.exp(1j*np.angle(c)),c+radius*np.exp(1j*np.angle(c))])
    for sign,goal in zip((-1,1),same):
        row=u@q.conj().T
        if d>1.e-10:
            row+=sign*np.exp(1j*np.angle(c))*np.sqrt(1-power)*residual.conj()/d
        require(np.linalg.norm(row)<=1+1e-8 and abs(row@t-goal)<=1e-8
                and np.max(abs(row@a-b))<=1.e-8,"unattainable signed endpoint")
    # Independently project with the normal equations in original coordinates.
    g=a.conj().T@a
    coeff=np.linalg.solve(g,a.conj().T@t)
    cg=b@coeff
    rg=np.linalg.norm(t-a@coeff)*np.sqrt(max(0.,1-(b@np.linalg.solve(g,b.conj())).real))
    require(max(abs(c-cg),abs(radius-rg))<=1.e-8,"Gram/QR disagreement")
    low,high=max(0.,abs(c)-radius)**2,(abs(c)+radius)**2
    require(0<=low<=high<=1+1.e-10,"nonphysical interval")
    return dict(condition=float(k),norm2=float(power),center=[float(c.real),float(c.imag)],radius=float(radius),
                residual=float(d),gram_error=float(max(abs(c-cg),abs(radius-rg))),power=[float(low),float(high)])


def targets(interval,nominal):
    lo,hi=interval
    readings=nominal*10**(np.array([-.08,0,.08])/10)
    return [bool(hi<p-.02 or lo>p+.02) for p in readings]+[
        bool(max(lo,readings[2]-.02)>min(hi,readings[0]+.02))]


def fit(fields,b,nominal):
    a=np.stack(fields[:2],axis=1)
    t=fields[2]
    x,y=[disk(a[:,i:i+1],b[i:i+1],t) for i in (0,1)]
    pair=disk(a,b,t)
    for r in (x,y):
        require(r["power"][0]<=pair["power"][0]+1.e-8 and r["power"][1]>=pair["power"][1]-1.e-8,
                "two constraints must nest")
    return dict(first=x,second=y,both=pair,excluded=targets(pair["power"],nominal))


def projection(field,w,pitch,pad):
    if pad:
        nx,ny=field.shape[-2:]
        field=np.pad(field,((0,0),(nx//2,nx-nx//2),(ny//2,ny-ny//2)))
    s,t,z,_,_,mask,*_=single.angular.angular_components(field[None],pitch,[w],upward=False)
    coeff=np.r_[(s*np.sqrt(z))[mask],(t/np.sqrt(z))[mask]]
    norm=np.linalg.norm(coeff)
    require(norm>0 and np.isfinite(norm),"no propagating flux")
    p=.5*norm**2*pitch**2/np.prod(field.shape[-2:])
    return coeff/norm,p


def load(case):
    from scripts.metric_gaussian_phase import anchor
    from scripts.qualify_finite_metric import widths,normal_flux
    folder=single.ROOT/case
    path=folder/"spectrum.json"
    require(digest(path)==CASES[case],"changed calibration")
    s=json.loads(path.read_bytes())
    np.testing.assert_allclose(s["wavelength_um"],WAVES,rtol=0,atol=1e-14)
    for key in ("temporal_aperture_power_qualified","guide_time_phase_qualified","phase_anchor_qualified"):
        require(s[key]==[True]*5,key)
    for role,n in (("device",70000),("reference",16667)):
        meta=folder/f"native/tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        raw=meta.with_suffix(".npz")
        m=s["native"][role]
        require(m==json.loads(meta.read_bytes()) and m["raw_sha256"]==digest(raw)
                and m["role"]==role and m["setup_backend"]=="gpu" and m["executed_steps"]==n
                and m["upper_z_colocated_um"]==.93 and m["output_x_lower_edge_um"]==-50.465,
                "changed field or plane")
        if role=="device":
            source=m["source_eh_sha256"]
        else:
            require(source==m["source_eh_sha256"],"different device launch")
    with np.load(raw,allow_pickle=False) as z:
        xx,yy=(z["upper_"+k+"_edges_um"] for k in "xy")
        x,y=xx[:-1],yy[:-1]
        full=z["upper"][...,0].astype(complex)
        np.testing.assert_array_equal(z["wavelength_um"],s["wavelength_um"])
    drift=np.linalg.norm(np.diff(full,axis=0).reshape(2,5,-1),axis=-1)
    peak=float(np.max(drift/np.linalg.norm(full[1:].reshape(2,5,-1),axis=-1)))
    require(peak<.002,"incident signal not stationary")
    field=full[-1]
    p=-normal_flux(field*np.sqrt(widths(xx,True)[:,None]*widths(yy,True)[None,:]),1.)
    gauge=s["common_physical_planes"]
    phase=np.array(gauge["gauge_real"])+1j*np.array(gauge["gauge_imag"])
    measured=anchor(field,x,y,np.array(s["wavelength_um"]),3.6,.04)
    np.testing.assert_allclose(phase,measured,rtol=0,atol=1.e-9)
    row=s["spectrum"]["s21"]
    b=(np.array(row["real"])+1j*np.array(row["imag"]))*phase
    np.testing.assert_allclose(abs(b)**2,s["native_power"],rtol=0,atol=1.e-9)
    return s,field,x,y,b,p,peak


def run():
    from scipy.ndimage import map_coordinates
    import tidy3d as td
    from tidy3d.components import beam
    cfg=json.loads(single.PLAN.read_bytes())
    require(td.__version__=="2.11.2" and cfg["sdk_beam"]==digest(beam.__file__)
            and cfg["angular"]==digest(single.angular.__file__),"different SDK or decomposition")
    (m,f,x,y,a,u,df),(n,g,X,Y,b,v,dg)=map(load,CASES)
    np.testing.assert_array_equal(x,X)
    np.testing.assert_array_equal(y,Y)
    require(m["receiver_sha256"]==n["receiver_sha256"] and m["vendor_guide_power"]==n["vendor_guide_power"]
            and m["commercial_reference_sha256"]==n["commercial_reference_sha256"],"receiver or vendor")
    for role in ("reference","device"):
        p,r=[z["native"][role] for z in (m,n)]
        require(all(p[k]==r[k] for k in ("dt_seconds","window_fs","epsilon_sha256","half_y_shape","pml"))
                and p["source_eh_sha256"]!=r["source_eh_sha256"],"changed material or identical source")
    summary=[]
    for i,w in enumerate(m["wavelength_um"]):
        tests=[]
        for pitch in (.08,.04):
            axes=[np.arange(t[0],t[-1],pitch) for t in (x,y)]
            points=np.meshgrid(*[np.interp(h,t,np.arange(len(t))) for h,t in zip(axes,(x,y))],indexing="ij")
            err=single.check_sdk(td,*axes,w)
            require(err<1.e-11,"analytic target mismatch")
            native=[np.stack([map_coordinates(z,points,order=1) for z in arr[i]]) for arr in (f,g)]
            sdk=single.ideal(*axes,w)
            for pad in (False,True):
                states,powers=zip(*(projection(out,w,pitch,pad) for out in [*native,sdk]))
                ratio=np.array([u[i],v[i]])/powers[:2]
                for mode in ("propagating","native"):
                    c=np.array([a[i],b[i]])
                    if mode=="propagating":
                        c*=np.sqrt(ratio)
                    tests.append(dict(pitch=pitch,pad=pad,mode=mode,normal_to_down=ratio.tolist(),sdk_error=err,
                                      **fit(states,c,m["vendor_guide_power"][i])))
        spread={mode:np.ptp([t["both"]["power"] for t in tests if t["mode"]==mode],axis=0).tolist()
                for mode in ("propagating","native")}
        summary.append(dict(wavelength_um=w,target=m["vendor_guide_power"][i],tests=tests,
                            excluded_all=np.all([t["excluded"] for t in tests],axis=0).tolist(),spread=spread,
                            sensitive=bool(np.max(list(spread.values()))>.002)))
        print(w,tests[2]["both"]["power"],summary[-1]["excluded_all"],spread,flush=True)
    return dict(plan=digest(PLAN),code=digest(__file__),single=digest(single.__file__),data=CASES,
                drift=[df,dg],exclusions=["-0.08 dB","nominal","+0.08 dB","one value for whole interval"],
                results=summary)


if __name__=="__main__":
    data=json.dumps(run(),allow_nan=False,separators=(",",":")).encode()
    with Path(sys.argv[1]).open("xb") as out:
        out.write(gzip.compress(data,mtime=0))

"""Signed finite-plane Gaussian and conditional passive one-port diagnostic."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import grating_angular_spectrum as angular

DOC=Path("docs/verification")
PLAN=DOC/"finite-fiber-launch-protocol.json"
ROOT=Path("datasets/finite-fiber-qualification/rectilinear")
RUNS=("axial30/taper-inner-30nm","collection/upper-wide","transverse/upper-transverse")
TH=np.deg2rad(14.5)
XC=3.6-.25*np.tan(TH)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def ideal(x,y,w,theta=TH):
    # Propagation axis is (-sin(theta),0,-cos(theta)), exp(-i omega t).
    c,s=np.cos(theta),np.sin(theta)
    u=x[:,None]-3.6
    z=.25*c-u*s
    q=1+1j*z*w/(np.pi*5.4**2)
    e=np.exp(2j*np.pi*z/w-((u*c+.25*s)**2+y**2)/(q*5.4**2))/q
    return np.array([0,1,0,c,0,-s])[:,None,None]*e


def check_sdk(td,x,y,w):
    g=td.GaussianBeamProfile(center=(3.6,0,1.18),size=(21.6,21.6,0),freqs=[td.C_0/w],
        angle_theta=TH,pol_angle=np.pi/2,direction="-",waist_radius=5.4)
    e,h=(g.analytic_beam(x=x-3.6,y=y,z=np.array([-.25]),background_n=np.ones(1,complex),
                         field=k)[...,0,0] for k in "EH")
    return np.max(abs(ideal(x,y,w)-np.vstack((e,h*td.ETA_0))))


def shape(x,y,e,w):
    u,v=np.meshgrid(x-XC,y,indexing="ij")
    ix=(abs(u)<=4)&(abs(v)<=4)
    u,v=u[ix],v[ix]
    delta=e[ix]*np.exp(2j*np.pi*u*np.sin(TH)/w)
    phase=np.angle(delta*delta.sum().conj())
    if np.max(abs(phase))>np.pi/2:
        raise ValueError("Ambiguous residual phase")
    a=np.column_stack((np.ones_like(u),u,v,u*u,v*v,u*v))
    p=np.linalg.lstsq(a,np.log(abs(delta))+1j*phase,rcond=None)[0]
    _,b,c,d,f,g=p.real
    tilt=np.rad2deg(np.arcsin(p[1].imag*w/(2*np.pi)-np.sin(TH)))
    shift=np.linalg.solve([[2*d,g],[g,2*f]],[-b,-c])
    return [tilt,XC+shift[0],np.sqrt(-1/d),np.sqrt(-1/f),np.std(phase-a@p.imag)]


def state(fields,w,pitch):
    s,t,z,_,_,keep,*_=angular.angular_components(fields[None],pitch,[w],upward=False)
    v=np.r_[(s*np.sqrt(z))[keep],(t/np.sqrt(z))[keep]]
    norm=np.linalg.norm(v)
    if not norm>0:
        raise ValueError("No incoming power")
    return v/norm


def distance(a,b):
    # Orthogonal residual avoids cancellation for a near-perfect match.
    return np.linalg.norm(b-a*np.vdot(a,b))


def decrease(p,d):
    if not (0<=p<=1 and 0<=d<=1):
        raise ValueError("Nonpassive input")
    return p-max(0.,np.sqrt(p*(1-d*d))-d*np.sqrt(1-p))**2


def analyze(td,raw,x,y,w,pitch,details):
    from scipy.ndimage import map_coordinates
    axes=[np.arange(a[0],a[-1],pitch) for a in (x,y)]
    grid=np.meshgrid(*[np.interp(b,a,np.arange(len(a))) for b,a in zip(axes,(x,y))],indexing="ij")
    native=np.stack([map_coordinates(v,grid,order=1) for v in raw])
    x,y=axes
    sdk=ideal(x,y,w)
    a,b=[state(v,w,pitch) for v in (native,sdk)]
    out=[distance(a,b)]
    if details==2:
        mask=abs(y)>6.33
        out.append(distance(a,state(sdk*(~mask),w,pitch)))
        for e,f,_,g,h,_ in (native,sdk):
            power=(f*g.conj()-e*h.conj()).real
            out.append(power[:,mask].sum()/power.sum())
    elif details:
        wrong=distance(a,state(ideal(x,y,w,-TH),w,pitch))
        err=check_sdk(td,x,y,w)
        if not (err<1e-11 and wrong>out[0]):
            raise ValueError(f"SDK or sign control {err}, {wrong}")
        # Exploratory localisation, with optimal single complex scale for Ey only.
        m,s=native[1],sdk[1]
        r=abs(m-s*np.vdot(s,m)/np.vdot(s,s))**2
        out.extend([wrong,err,r[:,abs(y)>5].sum()/r.sum(),*shape(x,y,m,w),*shape(x,y,s,w)])
    return out


def run():
    import tidy3d as td
    from tidy3d.components import beam
    cfg=json.loads(PLAN.read_bytes())
    nested=DOC/"finite-fiber-launch-nested.json"
    if json.loads(nested.read_bytes())["parent"]!=digest(PLAN):
        raise ValueError("Wrong nesting")
    spec=ROOT/RUNS[0]/"spectrum.json"
    for path,key in ((spec,"spectrum"),(angular.__file__,"angular"),(beam.__file__,"sdk_beam")):
        if digest(path)!=cfg[key]:
            raise ValueError(f"Source changed {key}")
    s=json.loads(spec.read_bytes())
    if td.__version__!="2.11.2" or not all(s["temporal_aperture_power_qualified"]):
        raise ValueError("Ineligible input")
    rows=[]
    for i,(case,pin) in enumerate(zip(RUNS,cfg["references"],strict=True)):
        path=ROOT/case/"native/tidy3d-mirror-y-20nm-reference-run-gpu.json"
        m=json.loads(path.read_bytes())
        h=path.with_suffix(".npz")
        if (digest(path)!=pin or digest(h)!=m["raw_sha256"] or m["role"]!="reference"
                or m["upper_z_colocated_um"]!=.93 or m["source_z_lower_edge_um"]!=1.18
                or m["executed_steps"]!=16667):
            raise ValueError(case)
        ids=[m[k] for k in ("source_eh_sha256","source_delay_sha256")]
        if i==0:
            source=ids
            if s["incident_field_check"]["raw_sha256"]!=m["raw_sha256"]:
                raise ValueError("Wrong spectrum")
        if ids!=source:
            raise ValueError("Changed launch")
        with np.load(h) as z:
            x,y=[z[f"upper_{k}_edges_um"][:-1] for k in "xy"]
            field=z["upper"][...,0].astype(complex)
            np.testing.assert_array_equal(z["wavelength_um"],s["wavelength_um"])
        drift=np.linalg.norm(np.diff(field,axis=0).reshape(2,5,-1),axis=-1)
        peak=np.max(drift/np.linalg.norm(field[1:].reshape(2,5,-1),axis=-1))
        if not peak<=.002:
            raise ValueError("Unsettled incident fields")
        data=[]
        if i==0:
            nodes=y
        if i==2:
            np.testing.assert_array_equal(y[11:-11],nodes)
        for v,w in zip(field[-1],s["wavelength_um"],strict=True):
            data.append(analyze(td,v,x,y,w,.08,0)+analyze(td,v,x,y,w,.04,(1,0,2)[i]))
            if i==2:
                data[-1]+=analyze(td,v[:,:,11:-11],x,nodes,w,.04,0)
        rows.append(dict(case=case,drift=peak,data=data))
    ds=np.array([[a[:2] for a in r["data"]] for r in rows])
    change=max(np.max(abs(ds[:,:,1]-ds[:,:,0])),np.max(abs(ds[:,:,1]-ds[0,:,1])))
    p=s["native_power"][0]
    readings=s["vendor_guide_power"][0]*10**(np.array([-.08,0,.08])/10)
    return dict(protocol=digest(PLAN),worker=digest(__file__),wavelength_um=s["wavelength_um"],
        nested=digest(nested),transverse="d80 d40 d_masked native_tail SDK_tail d_cropped",
        reading_offsets_dB=[-.08,0,.08],
        columns="d80 d40 [wrong_sign_d SDK_error outer_y_Ey_residual_share native(tilt_deg x_um wx_plane_um wy_um rms_rad) SDK(same)]",
        cases=rows,max_shift=change,sensitive=bool(change>.002),native1500=p,
        excess1500=(p-readings).tolist(),conditional_max_decrease1500=decrease(p,ds[0,0,1]))


if __name__=="__main__":
    b=json.dumps(run(),allow_nan=False,separators=(",",":")).encode()
    print(b.decode())
    out=DOC/"finite-fiber-launch.json.gz"
    if out.exists():
        if gzip.decompress(out.read_bytes())!=b:
            raise ValueError("Replay mismatch")
    else:
        with out.open("xb") as f:
            f.write(gzip.compress(b,mtime=0))

"""Test the frozen slab prediction. Directional diagnostics do not replace total-field gates."""
import gzip
import json
from pathlib import Path
import numpy as np
from scripts import measure_metric_straight as m
from scripts.metric_native_checkpoint import sha


def waves(e,h,w,beta):
    """Recover negative and positive x amplitudes at the Ey node.
    Hz lies half a lead cell right and half a step later. A left-going
    mode has negative Hz/Ey. All fields use the exp(+iwt) transform.
    """
    a=np.arcsin(.02*beta)
    s=h*np.exp(.5j*w)*2*np.sin(.5*w)/(.299792458*.036*beta)
    return (e*np.exp(1j*a)-s)/(2*np.cos(a)),(e*np.exp(-1j*a)+s)/(2*np.cos(a))


def reduce(nm):
    file=m.ROOT/"straight"/str(nm)/"receipt.json"
    raw=file.with_name("fields.npz")
    d=json.loads(file.read_bytes())
    x,z,inv,sites=m.setup(nm)
    if (d["fdtdx"]!="0.6.3" or d["steps"]!=m.N or d["platform"]!="gpu" or "NVIDIA" not in d["device_kind"]
            or d["dt_seconds"]!=m.DT or d["grid_shape"]!=[len(x)-1,1,125]
            or d["forecast"]!=sha(m.FORECAST) or d["raw"]!=sha(raw)):
        raise ValueError("Different acquisition")
    with np.load(raw) as data:
        for key,a in dict(x=x,y=[0.,.03],z=z,inv=inv,sites=sites).items():
            np.testing.assert_array_equal(data[key],a)
        tr=data["tr"]
        if tr.shape!=(m.N,2,2,125) or not np.isfinite(tr).all():
            raise ValueError("Incomplete traces")
        r=x[:-1]-x[-1351]-14
        _,b,f=m.mode(z,inv,1550)
        ey=(np.cos(50*np.arcsin(.02*b)*r)*np.exp(-r*r/8))[:,None,None]*f
        np.testing.assert_allclose(data["Ey0"],ey,atol=1e-12,rtol=1e-7)
    out=[]
    for nm in m.WAVES:
        w,b,f=m.mode(z,inv,nm)
        y=(tr@(f*np.gradient(z[:-1])))*np.exp(1j*w*np.arange(m.N))[:,None,None]
        e,h=y.mean(0)
        l,r=waves(e,h,w,b)
        out.append([y[:24000].mean(0),[e,h],[l,r]])
    return dict(receipt=sha(file),raw=d["raw"],seconds=d["synchronized_step_seconds"],
                jax=d["jax"],peak_MiB=d["board"]["global_peak_mib"],gpu=d["device_kind"]),out


def review():
    prior=Path("docs/verification/finite-fiber-axial30.json.gz")
    pred=json.loads(m.FORECAST.read_bytes())
    if (sha(prior)!=json.loads(m.PLAN.read_bytes())["prior"] or pred["protocol"]!=sha(m.PLAN)
            or pred["worker"]!=sha(Path(m.__file__))):
        raise ValueError("Inputs changed")
    old=json.loads(gzip.decompress(prior.read_bytes()))["axial"]["direct"]["guide_phase_delta_rad"]
    meta,data=zip(*(reduce(n) for n in (40,30)))
    # E and H far/near ratios, with the left-going part computed separately.
    a=np.array(data)
    support=abs(a[:,:,:2])
    minimum=support.min()
    relative=(support.min(1)/support.max(1)).min()
    if minimum==0:
        raise ValueError("Zero response")
    t=a[:,:,:2,:,0]/a[:,:,:2,:,1]
    early,end=(t[1]/t[0]).transpose(1,2,0)
    e,h=end
    l,r=a[:,:,2].transpose(2,0,1,3)
    left=l[:,:,0]/l[:,:,1]
    directional=left[1]/left[0]
    model=np.array([pred["phase_modulus"][k][0] for k in ("40","30")])
    phase=t[:,:,1,0]
    residual=np.angle(phase*np.exp(-1j*model))
    delta=np.angle(e*np.exp(-1j*np.diff(model,axis=0)[0]))
    grating=np.angle(e*np.exp(-1j*np.array(old)))
    cross=np.angle(e/h)
    tail=np.angle(e/early[0])
    gate=(np.max(abs(residual),0)<=.02)&(abs(delta)<=.02)&(abs(cross)<=.005)&(abs(tail)<=.005)
    return dict(forecast=sha(m.FORECAST),review=sha(Path(__file__)),jobs=meta,wavelength_nm=m.WAVES,
        min_signal=minimum,min_relative=relative,support=bool(minimum>1e-7 and relative>.01),
        Ey_transfer_rad=np.angle(phase),Ey_shift_rad=np.angle(e),shift_error_rad=delta,
        Ey_minus_Hz_rad=cross,tail_change_rad=tail,phase_pass=gate,
        Ey_ratio_squared=abs(e)**2,ratio_pass=abs(abs(e)**2-1)<=.01,
        minus_grating_rad=grating,trend_pass=abs(grating)<=.1,
        left_shift_rad=np.angle(directional),left_ratio_squared=abs(directional)**2,
        right_over_left_abs=abs(r/l))


if __name__=="__main__":
    print(json.dumps(review(),default=lambda x:x.tolist(),allow_nan=False,separators=(",",":")))

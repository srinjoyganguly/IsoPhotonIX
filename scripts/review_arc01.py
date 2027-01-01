"""Compare native differential transmission against the archived rail predictions."""
import cmath
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert
from scipy.signal.windows import tukey

from scripts import forecast_arc01 as before, measure_arc01 as run, reduce_bend_isolation as old
from scripts.measure_arc01 import DATA, ROLES, sha, load
from scripts.angular01 import check

GATES = [(h,o) for h in (15,17,19) for o in (-1,0,1)] + [None]
BASIS = np.array([1.49,1.52,1.55,1.58,1.61])


def read(r,j,role):
    from scripts.loaded_ring_x_registration import SOURCE_KEYS
    if j==2:
        root = DATA/"ring-leakage"
        rec,_ = old.stage(root,r,role)
        name = root/f"r{r}-{role}.json"
        perf = rec["performance"]
        g = rec["geometry"]
        ref,launch = run.bend.prepare(DATA/f"ring-matched-r{r}",r,role)[1:3]
    else:
        name,_,reg,_,ref,launch,case = run.context(r,j,role)
        rec = load(name)
        cpu = name.with_suffix(".cpu.json")
        baseline = run.inspect_cpu(cpu,reg,case)
        g = reg["geometry"]
        perf = rec["native"]["performance"]
        check(rec["fields"]==sha(name.with_suffix(".npz")) and rec["cpu"]==sha(cpu)
              and rec["registered"]==reg and rec["native"]["material_sha256"]==baseline["material"]
              and rec["reserved_mib"]==run.reserve_mib(r)
              and rec["admission"]["available_at_launch_mib"]>=rec["reserved_mib"],"arc inputs")
        if role!="straight":
            op = rec["native"]["reciprocal_operator"]
            check(all(op[k]==v for k,v in baseline["operator"].items()),"seam")
    check(g["vertical_center_shift_cells"]==j/4 and g["ring_x_shift_cells"]==.5
          and g["radius_um"]==before.RADIUS and g["resolution"]==r and g["pulse_end_um_c"]==12/run.bend.WIDTH,
          "arc geometry")
    check(perf["platform"]=="gpu" and perf["device"].startswith("cuda:")
          and perf["grid_shape"]==g["shape"] and perf["cells"]==np.prod(g["shape"])
          and 0<perf["cuda_event_elapsed_seconds"]<=rec["through_export_seconds"]
          and abs(perf["simulated_time_fs"]-perf["dt_seconds"]*1e15*perf["steps"])<1e-8,"GPU performance")
    event,=(f for f in name.parent.glob(name.stem+"-*.telemetry.json") if load(f)["stage_sha256"]==sha(name))
    trace=load(event)
    check(trace["returncode"]==0 and trace["samples"],"GPU telemetry")
    straight=role=="straight"
    with np.load(name.with_suffix(".npz"),allow_pickle=False) as f, np.load(launch,allow_pickle=False) as parent:
        for k in SOURCE_KEYS:
            np.testing.assert_array_equal(f[k],parent[k])
        for i in range(len(g["ports"])):
            for field in ("basis_E_","basis_H_"):
                np.testing.assert_array_equal(f[field+str(i)],parent[field+str(i if straight else 2*i)])
        dt=perf["dt_seconds"]*299792458*1e6
        stride=int(.2/dt)
        t=f["time_um_c"]
        waves=f["projections"].astype(float)
        check(waves.shape==(len(t),len(g["ports"]),5,2) and np.isfinite(waves).all(),"native waves")
        check(perf["steps"]==len(t)*stride and abs((158 if straight else 125)-t[-1])<dt*stride
              and abs(dt-ref["native"]["time_step_um_c"])<1e-12,"sampling")
        np.testing.assert_allclose(t,np.arange(1,len(t)+1)*stride*dt,rtol=0,atol=1e-12)
    audit=dict(sha=sha(name),telemetry=sha(event),performance=perf,through_export_s=rec["through_export_seconds"],
               elapsed_s=trace["wall_s"],samples=len(trace["samples"]),errors=len(trace["errors"]),
               sampled_mib=max(s[1] for s in trace["samples"]),temperature_C=max(s[-2] for s in trace["samples"]))
    return t,waves,audit,g


def packet(t,modes,k,center,gate):
    wavelength=2*np.pi/k
    weight=(wavelength-BASIS[1])/(BASIS[2]-BASIS[1])
    check(0<=weight<=1,"interpolation")
    signal=(1-weight)*modes[:,1]+weight*modes[:,2]
    if gate is not None:
        h,offset=gate
        info=old.packet(t,abs(hilbert(signal)),center,h,offset)
        ix=abs(t-center-offset)<=h
        taper=tukey(ix.sum(),alpha=.35)
    else:
        ix=np.ones(len(t),dtype=bool)
        taper=np.ones(len(t))
        info={}
    dt=t[1]-t[0]
    spectrum=dt*((np.exp(1j*k*t[ix])*taper)@modes[ix])
    a=(1-weight)*spectrum[1]+weight*spectrum[2]
    b=dt*sum(v*w*cmath.exp(1j*k*x) for x,w,v in zip(t[ix],taper,signal[ix],strict=True))
    err=float(abs(a-b))
    check(err<=1e-11*max(1.,abs(a)) and abs(a)>1e-10,"DFT cross-check")
    return a,dict(info,scalar_error=err)


def transmission(t,waves,k,straight,gate):
    a,launch=packet(t,waves[:,0,:,0],k,25,gate)
    b,end=packet(t,waves[:,1,:,int(not straight)],k,60 if straight else 104,gate)
    ratio=b/a
    power=float(abs(ratio)**2)
    ok=(.90 if straight else .50)<=power<=1.02
    if gate is not None:
        ok &= launch["isolated"] and end["isolated"]
    return ratio,dict(launch=launch,end=end,incident_ri=old.encode(a),out_ri=old.encode(b),
                      transmission_ri=old.encode(ratio),power=power,usable=bool(ok))


def collect(r,j,k):
    values=[]
    records={}
    for role in ROLES:
        t,waves,record,g=read(r,j,role)
        straight=role=="straight"
        gap=g["shape"][0]+1-2*g["ports"][0][0]
        if straight:
            length=g["ports"][1][0]-g["ports"][0][0]
        check(gap==length+1 and (straight or g["ports"][0][0]==g["ports"][1][0]),"excess lead")
        v,row=zip(*(transmission(t,waves,k,straight,gate) for gate in GATES))
        records[role]=dict(record,results=row)
        values.append(v)
    values=np.asarray(values)
    err=abs(values[1]-values[2])
    ok=(err<=.005)&np.all([[d["usable"] for d in records[x]["results"]] for x in ROLES],axis=0)
    return values,ok,length/r,dict(length_um=length/r,records=records,reciprocity=err.tolist(),usable=ok.tolist())


def compare(new,original,r,j,forecast,observed):
    v,a,L,_=new
    p,b,other,_=original
    k=forecast["k"]
    check(L==other and L>0 and all(np.all(abs(x)>0) for x in (v,p)),"mismatched paths")
    transfer=v/p
    straight=np.angle(transfer[0])
    ref=straight/(k*L)
    phase=np.angle(transfer[1:]/transfer[0])
    bend=phase-straight/(L*r)
    dn=bend/(k*np.pi*before.RADIUS)
    unwrap=(abs(straight)<np.pi/2)&np.all(abs(bend)<np.pi/2,axis=0)
    ok=a&b&unwrap
    reference=np.max(abs(ref[:,None]-forecast["axial"][j]),axis=1)
    loaded=dn[:,:,None]*forecast["scale_nm"]
    def score(diff,limit,valid):
        # First axis direction, second window, then prediction variants.
        gate=diff<=limit
        usable=valid.reshape(1,-1,*([1]*(gate.ndim-2)))
        passes=gate&usable
        return dict(passed=int(passes[:,:-1].sum()),total=passes[:,:-1].size,
                    eligible=int(np.broadcast_to(usable,gate.shape)[:,:-1].sum()),
                    eligible_misses=int((~gate&usable)[:,:-1].sum()),
                    max_error=float(diff[:,:-1].max()),full_record_passed=int(passes[:,-1].sum()),
                    full_record_total=passes[:,-1].size,full_record_max=float(diff[:,-1].max()),
                    within=gate.tolist())
    ref_ok=reference<=.0005
    eligible=ok&ref_ok
    rules={}
    for name,values in forecast["phase_rad"][j].items():
        err=abs(phase[:,:,None,None]-np.array(values))
        rules[name]=dict(phase=score(err,.1,eligible),
                         index=score(err/(k*np.pi*before.RADIUS),.0005,eligible))
    return dict(straight_rad=straight.tolist(),straight_delta=ref.tolist(),
                reference_error=reference.tolist(),reference_pass=ref_ok.tolist(),unwrap=unwrap.tolist(),
                phase_rad=phase.tolist(),bend_delta=dn.tolist(),eligible=eligible.tolist(),
                rules=rules,loaded_nm=loaded.tolist(),observed_nm=observed,
                loaded=score(abs(loaded-observed),.30,eligible))


def review(target):
    from scripts import review_quarter01 as q
    forecast=load(run.FORECAST)
    check(run.HASH==sha(run.FORECAST) and before.forecast(DATA)==forecast,"forecast")
    quarter=json.loads(gzip.decompress(target.read_bytes()))
    check(quarter["forecast"]==q.spec.FINGERPRINT and quarter["reducers"][0]==sha(q.__file__),"quarter")
    result=dict(forecast=run.HASH,reducer=sha(__file__),quarter=sha(target),windows=GATES,meshes={})
    for r in (24,28):
        row=forecast["meshes"][str(r)]
        shift=quarter["meshes"][str(r)]["quarter_minus_half"]
        check(shift["central_qualified"],"central shift")
        old_shift=before.angles.slope.load("ring-slope01")["meshes"][str(r)]["registered_nm"]
        measured=[old_shift,shift["central_shift_nm"]]
        stages=[collect(r,j,row["k"]) for j in (0,1,2)]
        summary=[compare(stages[j],stages[2],r,j,row,measured[j]) for j in (0,1)]
        result["meshes"][str(r)]=dict(stages=[s[-1] for s in stages],comparison=summary)
        for j,s in enumerate(summary):
            print(r,j,sum(s["eligible"][:-1]),s["loaded"]["passed"],
                  [(n,d["index"]["passed"],d["index"]["total"]) for n,d in s["rules"].items()])
    return result


if __name__=="__main__":
    target,out=map(Path,sys.argv[1:])
    report=review(target)
    with out.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False,separators=(",",":")).encode(),mtime=0))

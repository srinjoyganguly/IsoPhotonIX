"""Reintegrate every dual-width endpoint and score predeclared flux and shape tests."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import run_span01 as job, review_metric_transverse as control
from scripts.launch_pair01 import projection
from scripts import check_metric_launch as single
from scripts.run_span01 import require, read, sha

HOST={
    "span-fixed": "b20d8c4070dd01e65b73aa28f576c578fb9e0ef6b259ebef26c0e29815507593",
    "span-wide": "d2683e9b4c5d0a7d1fd4b83bc5db1f4c7157e4ec018049742b54004be5c0dbdb"
}
BASE={"transverse":"4be8624a3537d0d218421ced2f1df3f49e4d652a65bb3d53829ce390d562e63a",
      "sheet":"ae539a896fce9f31a3e0e418c9ded3410792e97f7485e52f8f7b514accfba2aa"}


def restrict(pair,edges):
    """Reintegrate just the shared air-plane samples, leaving the guide intact."""
    result={}
    for role,(meta,f) in pair.items():
        grid=f["upper_y_edges_um"]
        extra=len(grid)-len(edges)
        require(extra>0 and extra%2==0 and f["upper"].shape[-2]==len(grid)-1,"cropping dimensions")
        ix=slice(extra//2,-extra//2)
        np.testing.assert_array_equal(grid[ix],edges)
        result[role]=(meta,dict(f,upper_y_edges_um=edges,upper=f["upper"][...,ix,:]))
    return result


def beam_distances(reference):
    from scipy.ndimage import map_coordinates
    x,y=[reference["upper_"+key+"_edges_um"][:-1] for key in "xy"]
    out={}
    for pitch in (.08,.04):
        axes=[np.arange(t[0],t[-1],pitch) for t in (x,y)]
        ix=np.meshgrid(*(np.interp(d,t,np.arange(len(t))) for t,d in zip((x,y),axes)),indexing="ij")
        for f,w in zip(reference["upper"][-1,...,0],reference["wavelength_um"],strict=True):
            field=np.stack([map_coordinates(a,ix,order=1) for a in f.astype(complex)])
            expected=single.ideal(*axes,w)
            for pad in (False,True):
                a,b=(projection(z,w,pitch,pad)[0] for z in (field,expected))
                value=single.distance(a,b)
                if not pad:
                    np.testing.assert_allclose(a,single.state(field,w,pitch),rtol=0,atol=1.e-12)
                out.setdefault(f"{pitch}x{1+pad}",[]).append(float(value))
    require(len(out)==4 and all(len(v)==5 for v in out.values()),"incomplete beam")
    return out


def forecast(fixed,wide,gain):
    def signals(block):
        return (np.asarray(block[k],float) for k in ("incident_power","power"))
    before,p=signals(fixed)
    after,q=signals(wide)
    require(np.all(before>0) and np.all(after>0) and 0<gain<1,"bad input flux or gain")
    usable=np.logical_and(fixed["temporal_aperture_power_qualified"],wide["temporal_aperture_power_qualified"])
    predicted=p*before*gain**2/after
    delta=q-predicted
    return dict(available=usable.tolist(),incident_excess=(after-gain**2*before).tolist(),
                incident_pass=(usable&(after>gain**2*before)).tolist(),gain=gain,
                predicted=predicted.tolist(),residual=delta.tolist(),power_pass=(usable&(abs(delta)<=.002)).tolist(),
                guided_fixed=(p*before).tolist(),guided_wide=(q*after).tolist())


def parent(root,key):
    path=job.fixed.PROTOCOL.with_name(f"finite-fiber-{key}.json.gz")
    require(sha(path)==BASE[key],"changed prior")
    row=json.loads(gzip.decompress(path.read_bytes()))
    p=root/key/("upper-transverse" if key=="transverse" else "sheet-wide")
    require(sha(p/"spectrum.json")==row["spectrum_sha256"],"prior spectrum changed")
    for role,m in read(p/"spectrum.json")["native"].items():
        file=p/f"native/tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        require(m==read(file) and m["raw_sha256"]==sha(file.with_suffix(".npz")),"changed prior fields")
    return row


def validate_host(root):
    hosts={k:job.verify(root,k,v) for k,v in HOST.items()}
    for role in ("reference","device"):
        a,b=(hosts[k]["stages"][role]["metadata"] for k in job.CASES)
        require(a["epsilon_sha256"]==b["epsilon_sha256"] and a["source_eh_sha256"]==b["original_eh"]
                and a["source_delay_sha256"]==b["original_delay"] and a["verified_native_slices"]["upper"]==
                b["verified_native_slices"]["upper"],"unmatched CPU placements")
    return hosts


def reconstruct(root,study,host,details,small):
    report,_,basis,coarse,delta,edges=details
    prior=control.prior
    loc=root/job.DIRECTORY/study
    stored=read(loc/"spectrum.json")
    require(stored==prior.reduce(loc/"native",20) and stored["receiver_sha256"]==control.array_sha(basis)
            and stored["commercial_reference_sha256"]==report["vendor_sha256"]
            and stored["vendor_guide_power"]==report["vendor_power"] and stored["wavelength_um"]==report["wavelength_um"],
            "different spectrum or receiver")
    pair=control.native_pair(loc/"native","tidy3d",20,"gpu","run","mirror-y")
    times={}
    for role,(m,f) in pair.items():
        pre=host["stages"][role]
        require(job.check_native(root,m,f,False)==pre["control"] and m==stored["native"][role] and
                all(m[k]==pre["metadata"][k] for k in ("epsilon_sha256","worker_sha256","source_eh_sha256",
                    "study_implementation_sha256","study_dispatch_sha256","protocol_sha256")),
                "unexpected GPU placement")
        clk=control.clock(loc,role,m,horizons=job.fixed.END_FS,protocol=job.fixed.PROTOCOL)
        clk["windows"]=[dict(start=w["start"],end=w["end"],sha=w["sha256"],
            **{k:w["performance"][k] for k in ("acquisition_id","synchronized_step_seconds",
               "cuda_event_elapsed_seconds","compile_seconds")}) for w in m["performance"]["measured_windows"]]
        end=16667 if role=="reference" else 70000
        require(m["executed_steps"]==end and len(clk["windows"])==(3 if role=="reference" else 19)
                and clk["windows"][-1]["end"]==end,"wrong horizon")
        times[role]=clk
        prior.check_duration(pair,basis,role,len(m["window_fs"]),m["duration"])
    anchor=prior.old_aperture_gauge(restrict(pair,edges),delta)
    cut=restrict(pair,small)
    def observe(aperture):
        return prior.epoch(aperture,basis,anchor,control.settle(aperture,basis),coarse)
    full,shared=observe(pair),observe(cut)
    ratio=control.gauge(stored)/control.gauge({"common_physical_planes":anchor})
    for name,k in (("s11",2),("s21",1)):
        value=prior.crop.complex_history
        np.testing.assert_allclose(value(full["spectrum"][name]),value(stored["spectrum"][name])*ratio**k,
                                   rtol=0,atol=1e-11)
    np.testing.assert_allclose(np.multiply(full["power"],full["incident_power"]),
                               np.multiply(shared["power"],shared["incident_power"]),rtol=1e-11,atol=1e-12)
    m,r=pair["reference"]
    require(pair["device"][0]["source_eh_sha256"]==m["source_eh_sha256"]
            and pair["device"][0]["source_delay_sha256"]==m["source_delay_sha256"],"mismatched incident field")
    return dict(spectrum=sha(loc/"spectrum.json"),clock=times,beam=beam_distances(r),
                source=m["source_eh_sha256"],delay=m["source_delay_sha256"],hashes={
                    k:v[0]["epsilon_sha256"] for k,v in pair.items()},
                anchor=anchor,full=full,shared=shared,aperture=prior.contrast(shared,full),
                **{k:m[k] for k in ("original_eh","original_delay","sheet_gain","sheet_error") if k in m})

def baseline(root):
    parents=[parent(root,k) for k in BASE]
    with np.load(root/"transverse/upper-transverse/native/tidy3d-mirror-y-20nm-reference-run-gpu.npz",
                 allow_pickle=False) as z:
        small=z["upper_y_edges_um"]
    old,earlier=parents[0]["wide"],parents[1]["extended"]
    require(len(small)==193 and parents[0]["vendor_power"]==parents[1]["vendor_power"]
            and control.prior.contrast(old,earlier)["direct"]==parents[1]["sheet"]["direct"],
            "failed independent contrast of archived controls")
    return old,earlier,small


def review(root,fixed_only=False):
    from scripts import launch_pair01
    hosts=validate_host(root)
    old,earlier,small=baseline(root)
    details=control.controls(root)
    a,b=job.CASES
    compare=control.prior.contrast
    x=reconstruct(root,a,hosts[a],details,small)
    report=dict(code=sha(Path(__file__)),projection=sha(Path(launch_pair01.__file__)),
                target=sha(Path(single.__file__)),plan=job.PLAN,parents=BASE,host=HOST,
                wavelength_um=details[0]["wavelength_um"],vendor=details[0]["vendor_power"],
                fixed=x,boundary_common=compare(old,x["shared"]),boundary_full=compare(old,x["full"]))
    if fixed_only:
        return report
    y=reconstruct(root,b,hosts[b],details,small)
    require(x["source"]==y["original_eh"] and x["delay"]==y["original_delay"] and x["hashes"]==y["hashes"],
            "changed common material, launch or delay")
    ids=[v["acquisition_id"] for arm in (x,y) for v in arm["clock"].values()]
    require(len(set(ids))==4 and all(ids),"repeated acquisition")
    shape={k:(np.array(y["beam"][k])<v).tolist() for k,v in x["beam"].items()}
    return dict(report,wide=y,source=compare(x["full"],y["full"]),sheet=compare(earlier,y["full"]),
                shape_pass=shape,flux=forecast(x["full"],y["full"],y["sheet_gain"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--fixed-only",action="store_true")
    a=parser.parse_args()
    result=review(a.root.resolve(),a.fixed_only)
    with a.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    for arm in ("fixed","wide"):
        if arm in result:
            print(arm,result[arm]["full"]["vendor"])
    if "flux" in result:
        print(result["flux"],result["shape_pass"])

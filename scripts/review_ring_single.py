"""CPU replay after the two registered lower-only runs.

python -m scripts.review_ring_single datasets/ring-single docs/verification/ring-single.json.gz
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import measure_ring_single as run
from scripts import review_ring_box as box

sha,require,close = box.sha,box.require,box.close
fit,windows = box.fit,box.WINDOWS
NAMES = ("narrow","wide")
PULSE = run.RULE.with_name("ring-pulse.json.gz")


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def baseline(folder,case):
    m = case["mesh"]
    fields = []
    for role,stage in zip(run.box.ROLES,case["stages"],strict=True):
        p = folder/f"r{m}-{role}.json"
        raw = p.with_suffix(".npz")
        require(stage["role"]==role and sha(p)==stage["receipt_sha256"] and
                sha(raw)==stage["fields_sha256"],"Changed box data")
        with np.load(raw) as f:
            if not fields:
                ref = {k:f[k] for k in ("time_um_c","projections","basis_E_0","basis_H_0","crop")}
            fields.append(f["cuts"])
    g = json.loads(p.read_bytes())["geometry"]
    basis = run.arm.bend.aperture(g,"loaded")
    ref.update({k:basis[k] for k in ("ui","zi")})
    np.testing.assert_array_equal(ref["crop"],case["crop"])
    return ref,fields


def compare_sections(single,loaded,g):
    m = g["resolution"]
    mid = loaded["permittivity_midplane"]
    cross = loaded["permittivity_cross_section"]
    for i in range(3):
        y = (np.arange(mid.shape[1])+.5*(i==1)-mid.shape[1]/2)/m
        jj = np.flatnonzero(abs(y-g["bus_y_um"])<g["width_um"]/2+.5/m)
        cross[i,jj] = cross[i,jj[-1]+1]
        if i==1:
            mid[:,jj] = mid[:,jj[-1]+1,None]
    np.testing.assert_array_equal(mid,single["permittivity_midplane"])
    np.testing.assert_array_equal(cross,single["permittivity_cross_section"])
    for k in ("reciprocal_links_midplane","inverse_xy_midplane","time_um_c","xyz_grid","axes","crop",
              "basis_E_0","basis_H_0","basis_E_1","basis_H_1"):
        np.testing.assert_array_equal(single[k],loaded[k])


def capture(folder,case,like):
    m = case["mesh"]
    old = folder.with_name("ring-box")/f"r{m}-loaded.json"
    loaded = json.loads(old.read_bytes())
    rec = run.bind(run.arm.validate)(folder,m,run.ROLE)
    path = folder/f"r{m}-{run.ROLE}.json"
    meta = box.telemetry(path,rec,loaded)
    g = loaded["geometry"]
    digest,counts = run.SINGLE[m]
    proof = dict(original=loaded["material_sha256"],single=digest,changed=counts)
    require(rec["material_sha256"]==digest and rec["geometry"]==dict(g,buses_y_um=[-g["bus_y_um"]])
            and rec["operator"]==dict(loaded["operator"],intervention=proof)
            and all(rec[k]==loaded[k] for k in ("launch_sha256","source","versions")),
            "Unmatched intervention")
    with np.load(path.with_suffix(".npz")) as f, np.load(old.with_suffix(".npz")) as prior:
        compare_sections(f,prior,g)
        a = f["cuts"]
    require(a.shape==like.shape and a.dtype==like.dtype and np.isfinite(a).all()
            and np.any(a,axis=(0,2,3,4)).all(),"Invalid lower-only traces")
    return dict(**meta,proof=proof),a


def aperture(fields,m,weights):
    """One row per pulse window or phasor. Time samples use real E cross H."""
    r,*raw = [x.astype(float) if weights is not None else x for x in fields]
    o,s,l = [x-r for x in raw]
    b,c,d = l-s,s-o,l-o
    def integrate(v):
        return weights@v if weights is not None else v
    def power(x):
        return integrate(fit.flux(x,1/m))*(2 if weights is not None else 1)
    qo,qs,ql = map(power,(o,s,l))
    require(np.all(ql!=0),"Undefined loaded flux")
    qb,qc,qd = map(power,(b,c,d))
    # Polarization identity for the signed flux, independent of the norm split.
    mixed = (qd-power(b-c))/2
    close(qd,qb+qc+mixed)
    def components(i):
        def dot(x,y):
            t = np.einsum("tijk,tijk->t",x[:,i],y[:,i].conj()).real
            return integrate(t)
        normalization = dot(l,l)
        require(np.all(normalization>0),"Absent loaded field")
        return np.stack([dot(x,x) for x in (b,c,d)]+[dot(b,c),dot(b,d)])/normalization
    e,h = components(slice(2)),components(slice(2,4))
    nb,nc,nd,bc,bd = (e+h)/2
    require(np.all(nd>0),"Degenerate loaded/open comparison")
    close(nd,nb+nc+2*bc)
    close(2*bd,nd+nb-nc)
    return np.stack([bd/nd,np.sqrt(nb),np.sqrt(nc),np.sqrt(nd),(ql-qs)/abs(ql),
                     (qs-qo)/abs(ql),qo,qs,ql,qb,qc,qd,mixed,2*bc,
                     *map(power,raw),*np.sqrt(e[:3]),*np.sqrt(h[:3])],axis=1)


def measure(fields,m,crop,weights=None):
    def cuts(index):
        return [v[:,index] for v in fields]
    narrow = [a[:,:,slice(*crop[0]),slice(*crop[1])] for a in cuts(6)]
    metrics = [aperture(group,m,weights) for group in (narrow,cuts(6))]
    faces = []
    for i in range(6):
        r,*others = cuts(i)
        if weights is not None:
            r = r.astype(float)
        f = np.stack([fit.flux(x-r,1/m) for x in others],axis=1)
        faces.append(f if weights is None else 2*(weights@f))
    return np.stack(metrics,axis=1),np.stack(faces,axis=1)


def packets(fields,m,ref,west):
    t = ref["time_um_c"]
    dual = fit.weights(fit.basis(ref),1/m)[1]
    u,v = [slice(*s) for s in ref["crop"]]
    r,*others = [f[:,6,:,u,v].astype(float) for f in fields]
    signals = np.array([(x-r).reshape(len(t),-1)@dual for x in others])
    box.masks(signals[[0,2]],t,west)
    freq = np.fft.fftfreq(len(t))
    gain = np.where((freq==0)|(freq==-.5),1,2*(freq>0))
    env = abs(np.fft.ifft(np.fft.fft(signals[1])*gain))
    return [box.arm.bend.packet(t,env,west["centre_um_c"],h,d)
            if np.any(env[abs(t-west["centre_um_c"]-d)<=h])
            else dict(isolated=False,peak_offset_um_c=None,edge_ratio=None) for h,d in windows]


def reduce_case(ref,fields,case,west):
    m = case["mesh"]
    t = ref["time_um_c"]
    centre = case["centre_um_c"]
    s_flags = packets(fields,m,ref,west)
    incident = [fit.incident(ref,wave) for wave in fit.WAVES]
    close(incident,[complex(*z) for z in case["incident_ri"]])
    phase = np.stack([fit.window(t,centre+d,h,wave)/inc
                      for wave,inc in zip(fit.WAVES,incident,strict=True) for h,d in windows])
    spec = [box.transform(phase,f) for f in fields]
    spectra,faces = measure(spec,m,case["crop"])
    for j,old in enumerate(case["rows"]):
        # The prior receipt rounded to eight significant figures.
        def compare(x,y):
            np.testing.assert_allclose(x,y,rtol=5.1e-8,atol=1e-16)
        compare(faces[j,:,0],old["face_open"])
        compare(faces[j,:,2],old["face_loaded"])
        for plane,name in enumerate(NAMES):
            a = spectra[j,plane]
            b = old[name]
            compare([a[3],a[4]+a[5],a[6],a[8]],[b["field_error"],b["change"],b["open"],b["loaded"]])
    dt = t[1]-t[0]
    weights = abs(phase[:len(windows)]*incident[0])**2/dt
    pulse,pulse_faces = measure(fields,m,case["crop"],weights)
    old, = [v for v in load(PULSE)["records"] if v["mesh"]==m]
    close(pulse[:,:,4]+pulse[:,:,5],np.array(old["change"])[:,::-1])
    status = "".join({True:"P",False:"F",None:"-"}[a["joint_pass"]] for a in case["rows"])
    require(status[:18]==status[18:],"Unmatched parent masks")
    return dict(mesh=m,status=status,single=s_flags,apertures=np.concatenate((spectra,pulse)).tolist(),
                faces=np.concatenate((faces,pulse_faces)).tolist())


def describe(values):
    if not len(values):
        return dict(n=0)
    share,b,_,_,flux = values[:,:,:5].transpose(2,0,1)
    passed = (b<=.15)&(abs(flux)<=.05)
    return dict(n=len(values),aligned_ranges=np.stack((share.min(0),share.max(0)),axis=1).tolist(),
                upper_larger=(share>.5).sum(0).tolist(),within=passed.sum(0).tolist())


def summarize(r):
    a = np.asarray(r["apertures"])
    eligible = np.asarray(list(r["status"]+r["status"][:18]))!="-"
    isolated = np.tile([p["isolated"] for p in r["single"]],3)
    def groups(mask):
        return [describe(x[k]) for x,k in ((a[:36],mask[:36]),(a[36:],mask[36:]))]
    return dict(mesh=r["mesh"],status=r["status"],single=r["single"],
                primary=groups(eligible),with_single=groups(eligible&isolated),
                effects=a[:,:,:6].tolist(),fixed=[dict(apertures=r["apertures"][i],faces=r["faces"][i])
                                                  for i in (22,40)])


def decision(summary,name):
    groups = [g for r in summary for g in r[name]]
    if not all(g["n"] for g in groups):
        return "insufficient coverage"
    limits = np.vstack([g["aligned_ranges"] for g in groups])
    if np.all(limits[:,0]>.5):
        return "upper loading"
    return "continuation" if np.all(limits[:,1]<.5) else "mixed"


def write(path,result):
    blob = box.arm.original.encode(result)
    if not path.exists():
        with path.open("xb") as f:
            f.write(blob)
    require(path.read_bytes()==blob,"Changed replay")


def report(folder):
    rule = json.loads(run.RULE.read_bytes())
    arm_path = folder.with_name("ring-arm")/"full.json.gz"
    require(sha(box.OUTPUT)==rule["box"] and sha(arm_path)==rule["arm"],"Changed controls")
    require(sha(PULSE)=="cccf73b575f2872bbda246d0c3d2b3943a42d9c3d7c7a3e49b9c2870058fc6dd"
            and sha(fit.__file__)=="346a3a8035898531ce77bb99c8bc82dff5ce816de8a56dca80881f86f8f5a62e",
            "Different pulse reference or projections")
    prior,arm = load(box.OUTPUT),load(arm_path)
    require(prior["reducer_sha256"]==sha(box.__file__) and arm["reducer_sha256"]==sha(box.arm.__file__)
            and arm["windows"]==list(map(list,windows)) and arm["wave_um"]==list(fit.WAVES),
            "Unregistered parent")
    ids = {stage["acquisition_id"] for p in prior["records"] for stage in p["stages"]}
    ids.update(s["performance"]["acquisition_id"] for a in arm["records"] for s in a["stages"])
    rows,stages = [],[]
    for case,a in zip(prior["records"],arm["records"],strict=True):
        require(case["mesh"]==a["mesh"],"Unmatched meshes")
        west, = [v for v in a["passages"] if v["angle"]==180]
        ref,fields = baseline(folder.with_name("ring-box"),case)
        meta,single = capture(folder,case,fields[-1])
        require(meta["acquisition_id"] not in ids,"Duplicate acquisition")
        ids.add(meta["acquisition_id"])
        stages.append(meta)
        rows.append(reduce_case(ref,[*fields[:2],single,fields[-1]],case,west))
        del fields,single
    full = folder/"full.json.gz"
    write(full,rows)
    summaries = [summarize(r) for r in rows]
    return dict(protocol=sha(run.RULE),script=sha(__file__),worker=sha(run.__file__),full=sha(full),
                primary=decision(summaries,"primary"),with_single=decision(summaries,"with_single"),
                stages=stages,records=summaries,wave_um=fit.WAVES,windows=windows,
                order="Two wavelengths then real transport. Each follows windows, narrow then wide. Fixed second wavelength and pulse 17/0.",
                status="Original joint outcomes by wavelength. F fail, - ineligible, P pass. Pulse inherits corresponding timing.",
                fields="O open, S single, L loaded. D=L-O, B=L-S, C=S-O. Common straight subtracted. Same illumination.",
                effects="Aligned B share, balanced B C D, signed (L-S) (S-O) flux changes over absolute loaded.",
                extra="Full and fixed append matched flux O S L B C D, mixed flux, twice B,C inner product, raw flux O S L, separate E then H errors B C D.",
                faces="Outward -x +x -y +y -z +z matched flux O S L. Pulse integral in native launch units.",
                groups="Spectra then pulse. Within counts S vs L field and flux jointly only. No change to prior qualification.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    result = report(a.folder)
    write(a.output,result)
    print(result["primary"],result["with_single"])

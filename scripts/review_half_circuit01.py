"""Test an assumed symmetric four-port against the complete two-coupler response."""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from backend.compact_network import PHASE_CONVENTION,solve_circuit
from backend.optical_touchstone import export_touchstone,import_touchstone
from scripts import half_circuit01 as h

r,b,c = h.prior,h.b,h.c
OUT = h.PLAN.with_suffix(".json.gz")
NAMES = ("left_lower","left_upper","right_lower","right_upper")
CASE_NOTE = "One Meep drive, other columns inferred by symmetry. Diagnostic only."


def complete(t,u):
    """Through and return pairs in cross, bar order."""
    x,y = t.T
    a,d = u.T
    return np.array([[d,a,y,x],[a,d,x,y],[y,x,d,a],[x,y,a,d]]).transpose(2,0,1)


def cascade(t,u,divisor=1,feedback=True):
    # Parity reduction in the basis (lower+upper, upper-lower).
    p = np.array([[1.,-1.],[1.,1.]])
    a,d = t@p,u@p
    if min(abs(1-d**2).ravel())<1e-10:
        raise ValueError("Singular feedback")
    z = a*a/divisor
    if feedback:
        z /= 1-d**2
        d *= 1+z
    return complete(z@p.T/2,d@p.T/2)


def model(m,case,wave,lead,matrix,source):
    ports = []
    for j,name in enumerate(NAMES):
        sign = -1 if j<2 else 1
        ports.append(dict(name=name,profile_id="strip500",reference_plane_um=4.75*sign,
               center_y_um=1.25 if j%2 else -1.25,outward="-x" if sign<0 else "+x",
               neff_real=(lead*wave/(2*np.pi))[::-1].tolist(),neff_imag=[0.]*len(wave)))
    s = matrix[::-1]
    return dict(schema="isophotonix-compact-model",schema_version=1,name=f"Diagnostic m{m} half {case}",
             basis_id=f"Ey-centre-m{m}",normalization="unit-modal-power",phase_convention=PHASE_CONVENTION,
             wavelength_um=wave[::-1].tolist(),valid_bin=[True]*len(wave),ports=ports,
             source=dict(kind="analytical",label=CASE_NOTE,config_sha256=h.PIN,
                         implementation_sha256=c.sha(Path(__file__)),sparameters_sha256=source),
             s_real=s.real.tolist(),s_imag=s.imag.tolist())


def network(block,cross=False,length=0.):
    return dict(schema="isophotonix-circuit",schema_version=1,models={"half":block},
        instances=[dict(id=k,model="half") for k in ("a","b")],
        connections=[dict(a=["a",NAMES[2+i]],b=["b",NAMES[i^int(cross)]],length_um=length) for i in range(2)],
        external_ports=[dict(name=k,endpoint=["a" if i<2 else "b",k]) for i,k in enumerate(NAMES)])


def readout(data):
    x = solve_circuit(data)
    if not all(x["valid_bin"]) or x["external_ports"]!=list(NAMES):
        raise ValueError(x["rows"])
    return (np.asarray(x["s_real"])+1j*np.asarray(x["s_imag"]))[::-1]


def reject(block):
    bad = deepcopy(block)
    bad["ports"][0]["profile_id"] = "incompatible"
    try:
        solve_circuit(network(bad))
    except ValueError as exc:
        if "same modal profile" not in str(exc):
            raise
    else:
        raise ValueError("Profile mismatch accepted")
    bad = deepcopy(block)
    bad["ports"][0]["neff_real"][1] += .01
    x = solve_circuit(network(bad))
    if x["valid_bin"]!=[True,False,True] or x["s_real"][1] is not None:
        raise ValueError("Index mismatch accepted")


def interchange(block,first,target):
    import skrf
    if version("scikit-rf")!="1.8.0":
        raise ValueError("Independent reader version")
    stream,side = export_touchstone(block)
    restored = import_touchstone(stream,json.loads(json.dumps(side,allow_nan=False)))
    if restored!=block:
        raise ValueError("Model round trip")
    reject(restored)
    with TemporaryDirectory(dir=h.ROOT) as tmp:
        p = Path(tmp)/"half.s4p"
        p.write_bytes(stream)
        ext = skrf.Network(str(p))
        np.testing.assert_allclose(ext.f,299792458e6/np.array(block["wavelength_um"])[::-1],rtol=2e-15)
        np.testing.assert_array_equal(ext.z0,np.ones_like(ext.z0))
        joined = skrf.cascade(ext,ext)
    errors = [float(np.max(abs(a-b))) for a,b in ((first,ext.s),(target,readout(network(block))),
              (target,readout(network(restored))),(target,joined.s))]
    if not np.isfinite(errors).all() or max(errors)>1e-11:
        raise ValueError(("Interchange",errors))
    return sha256(stream).hexdigest(),errors


def fingerprint(block):
    data = json.dumps(block,sort_keys=True,allow_nan=False,separators=(",",":"))
    return sha256(data.encode()).hexdigest()


def export(mesh,case,dest):
    # Delivery from the tracked signed rows requires neither a solver nor scikit-rf.
    x = b.r.packet("circuit01-half")
    d = x["rows"][f"{mesh}-{case}"]
    if (x["review"]!=c.sha(Path(__file__)) or x["plan"]!=c.sha(h.PLAN)
            or x["measure"]!=c.sha(Path(h.__file__))):
        raise ValueError("Changed report")
    _,u,t = np.split(np.asarray(d["s"])@[1,1j],3,axis=1)
    wave = np.asarray(x["wave"])
    lead = np.asarray(x["lead"][mesh])
    block = model(int(mesh),case,wave,lead,complete(t,u),d["data"])
    stream,side = export_touchstone(block)
    restored = import_touchstone(stream,json.loads(json.dumps(side,allow_nan=False)))
    if (fingerprint(block)!=d["model"] or block!=restored
            or sha256(stream).hexdigest()!=d["stream"]):
        raise ValueError("Changed export")
    data = network(restored)
    np.testing.assert_allclose(readout(data),cascade(t,u),atol=1e-11,rtol=0)
    dest.mkdir()
    (dest/"half.s4p").write_bytes(stream)
    docs = dict(basis=side,model=block,circuit=data,result=solve_circuit(data),comparison=d)
    for name,v in docs.items():
        with (dest/(name+".json")).open("x") as f:
            json.dump(v,f,indent=2,allow_nan=False)
    (dest/"README.txt").write_text(CASE_NOTE+"\nValidity flags identify numerical input bins only. "
       "See comparison.json and circuit01.md for failures, passivity and limits. No process calibration.\n"
       "Each local plane lies at x = +/-4.75 um, touching at global x=0, outer planes +/-9.5 um. "
       "Ports left lower, left upper, right lower, right upper. Unit power with positive centre Ey. "
       "exp(-iwt), forward exp(+i beta L). S[out,in] in ascending Hz, circuit in ascending um.\n")



def measured(m,case):
    root = h.ROOT/f"{m}-{case}"
    p = root/"review.json"
    d = c.read(p)
    k = d["key"]
    if (c.sha(h.PLAN)!=h.PIN or k["plan"]!=h.PIN or k["worker"]!=c.sha(Path(h.__file__))
            or k["mesh"]!=m or k["case"]!=case or k["timer"]!=h.timer.identity()
            or [d["receipt"],*d["stage"]]!=b.r.stage(root,k) or d["clock"]!=c.sha(root/"ports.json")
            or d["raw"]!=c.sha(root/"fields.npz")
            or d["limit"]!=h.timer.guard.check(root,dict(k,earlier=None))):
        raise ValueError("Changed measurement")
    v = np.array(d["s"])@[1,1j]
    check = r.compare(v[:,[0,1,4,5]],np.array(d["mutual"])@[1,1j])
    if check!=d["overlap"]:
        raise ValueError("Changed projection")
    return v,dict(data=c.sha(p),stage=d["stage"],limit=d["limit"],overlap=check,s=d["s"])


def tests(a,z):
    p,q = (r.parity(v) for v in (a,z))
    if np.min(abs(np.stack([p,q]))**2)<=.02:
        raise ValueError("Dark through parity")
    return [r.compare(a[:,:2],z[:,:2]),r.compare(a[:,2:],z[:,2:]),b.old.summary(np.angle(p/q))]


def trial(m,case):
    frequency = np.asarray(c.model()["frequency_per_um"])
    H = b.old.archived(m,frequency)[0]
    col,_,lead = b.rates(m)
    if case=="S":
        z = np.zeros_like(col)
        z[:,1] = H
    elif case=="2":
        z = col
    else:
        z = b.r.column(b.r.packet("circuit01")["rows"][f"{m}-{case}"]["s"])
    v,d = measured(m,case)
    far,u,t = np.split(v,3,axis=1)
    first = complete(t,u)
    two = cascade(t,u)
    block = model(m,case,1/frequency,lead,first,d["data"])
    stream,errors = interchange(block,first,two)
    main = tests(two[:,:,3],z)
    if case=="S":
        far_check = tests(v[:,:4],z)
        line = r.compare(t[:,1:]**2,H[:,None])
        extra = dict(extended=far_check,line=line)
        through = (line[0]=="ppp" and all(v[0]=="pppppp" for v in far_check[:2])
                   and not far_check[2][2])
    else:
        extra = dict(extended=tests(cascade(far,u,H[:,None])[:,:,3],z))
        through = True
    controls = [r.compare(readout(network(block,**v))[:,:2,3],z[:,:2])
                for v in (dict(cross=True),dict(length=.25))]
    passive = [float(np.linalg.svd(x,compute_uv=False).max()) for x in (first,two)]
    reciprocal = [float(np.max(abs(x-x.transpose(0,2,1)))) for x in (first,two)]
    ok = (max(passive)<=1+1e-6 and max(reciprocal)<=1e-6 and through
          and all(v[0]=="pppppp" for v in main[:2]) and not main[2][2]
          and all("f" in v[0] for v in controls) and d["overlap"][0]=="p"*12)
    return dict(d,model=fingerprint(block),stream=stream,errors=errors,primary=main,controls=controls,
        simple=tests(cascade(t,u,feedback=False)[:,:,3],z),singular=passive,
        reciprocity=reciprocal,passed=bool(ok),**extra)


def report(meshes,omit_last=False):
    if omit_last and (24 not in meshes or (h.ROOT/"24-2/stage.json").exists()):
        raise ValueError("Only an unmeasured optional 24-2 can be omitted")
    rows = {f"{m}-{case}":trial(m,case) for m in meshes for case in h.CASES
            if not (omit_last and (m,case)==(24,"2"))}
    return dict(omitted=["24-2"] if omit_last else [],plan=h.PIN,review=c.sha(Path(__file__)),measure=c.sha(Path(h.__file__)),
        wave=(1/np.asarray(c.model()["frequency_per_um"])).tolist(),
        lead={str(m):b.rates(m)[2].tolist() for m in meshes},full=c.sha(r.OUT),rows=rows,passed=all(v["passed"] for v in rows.values()),note=CASE_NOTE,
        order="Frequency as bend01. Measured far lower/upper, right returns, centre lower/upper. "
              "Primary, simple (no feedback) and extended (far with straight correction or direct S): "
              "through, return scores per bend01 and parity phase. Controls crossed then 0.25 um. "
              "Singular maxima and reciprocity errors for half then cascade. Interchange max complex "
              "errors external read, compact, reimport, external cascade.")


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode=="export":
        mesh,case,out = args
        export(mesh,case,Path(out))
        print(CASE_NOTE)
    elif mode in ("write","check"):
        omit_last = args==["--omit-unmeasured-24-2"]
        meshes = (16,20,24) if omit_last else tuple(map(int,args)) or (16,20,24)
        if meshes not in ((16,20),(16,20,24)):
            raise ValueError("Protocol mesh set")
        x = report(meshes,omit_last)
        data = b.r.b.encoded(x)
        if mode=="write":
            with OUT.open("xb") as f:
                f.write(data)
        if data!=OUT.read_bytes():
            raise ValueError("Review changed")
        print(c.sha(OUT),x["passed"])
    else:
        raise ValueError("Expected write, check or export M CASE DIRECTORY")

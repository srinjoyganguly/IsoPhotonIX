"""Acquire open radiation modes and measure their effect at a finite-height step."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from backend.open_vector_modes import solve_vector_section
from backend.vector_eme import port_power, port_powers_for_drive, vector_network
from backend.vector_eme_geometry import vector_spec

PROTOCOL = Path("docs/verification/vector-eme-open-radiation-basis-protocol.json")
TIDY = Path("docs/verification/vector-eme-third-tidy.json")
OFFSETS = (.035, .105)
COUNTS = (0, 2, 4, 8)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n")


def pair(value):
    return [float(value.real),float(value.imag)]


def joint(mode):
    e,h=(mode[q][1:].ravel() for q in ("E","H"))
    return np.r_[e/np.linalg.norm(e),h/np.linalg.norm(h)]/np.sqrt(2)


def original(root, span):
    folder=root/"recovered"/f"w{span}-p0.75"
    cfg=json.loads((folder/"config.json").read_bytes())
    spec=vector_spec(cfg)
    if spec["span_um"]!=[span,span] or cfg["mode_count"]!=3 or cfg["pml_um"]!=.75 or cfg["wavelength_um"]!=[1.55]:
        raise ValueError("The physical source project changed.")
    return folder,cfg,spec


def acquire(root, span):
    folder,cfg,spec=original(root,span)
    cache=root/"radiation-basis"/f"w{span}"
    cache.mkdir(exist_ok=True,parents=True)
    for side,section in enumerate(spec["sections"]):
        shape={key:section[key] for key in ("size_um","center_um","index")}
        for offset in OFFSETS:
            label=f"side{side}-shift{offset}"
            marker=cache/(label+".json");archive=cache/(label+".npz")
            binding=dict(protocol=digest(PROTOCOL),operator=digest(Path("backend/open_vector_modes.py")),
                         external_ports=digest(folder/"arrays.npz"),width_um=shape["size_um"][0],window_um=span,
                         shift=cfg["background_index"]-offset)
            if marker.exists():
                saved=json.loads(marker.read_bytes())
                if saved["binding"]!=binding or ("field_sha256" in saved and digest(archive)!=saved["field_sha256"]):
                    raise ValueError("A cached acquisition changed its numerical or physical source.")
                continue
            t=perf_counter()
            try:
                modes=solve_vector_section(shape,span_um=spec["span_um"],grid=spec["grid"],wavelength_um=1.55,
                        background_index=spec["background_index"],pml_um=.75,guess_index=binding["shift"],mode_count=8)
            except (ValueError,RuntimeError) as exc:
                write(marker,dict(binding=binding,seconds=perf_counter()-t,error=str(exc)))
                continue
            np.savez_compressed(archive,E=np.asarray([m["E"] for m in modes]),H=np.asarray([m["H"] for m in modes]),
                                beta=np.asarray([m["beta"] for m in modes]))
            summary=[dict(n_eff=pair(m["n_eff"]),pml=m["pml_fraction"],residual=m["residual"],
                          axial_flux=port_power([m],np.ones(1))) for m in modes]
            write(marker,dict(binding=binding,seconds=perf_counter()-t,field_sha256=digest(archive),modes=summary))
            print(span,label,len(modes),flush=True)


def load_bases(root,span):
    folder,cfg,spec=original(root,span)
    nc=cfg["background_index"]
    cache=root/"radiation-basis"/f"w{span}"
    baseline=json.loads((folder/"metadata.json").read_bytes())["wavelengths"][0]
    external=[]
    records=[]
    with np.load(folder/"arrays.npz",allow_pickle=False) as native:
        native_s=native["S"][0]
        for side in range(2):
            dA=np.prod(np.asarray(spec["span_um"])/spec["grid"])
            external.append([dict(E=native["E"][side,m],H=native["H"][side,m],beta=native["beta"][0,side,m],dA=dA) for m in range(3)])
    for side in range(2):
        candidates=[]
        for offset in OFFSETS:
            path=cache/f"side{side}-shift{offset}.json"
            stamp=json.loads(path.read_bytes())
            if "error" in stamp:continue
            archive=path.with_suffix(".npz")
            if digest(archive)!=stamp["field_sha256"]:raise ValueError("A radiation field archive changed.")
            with np.load(archive,allow_pickle=False) as data:
                for i,desc in enumerate(stamp["modes"]):
                    candidates.append((dict(**desc,shift=stamp["binding"]["shift"],ordinal=i),dict(
                            E=data["E"][i],H=data["H"][i],beta=data["beta"][i],dA=dA)))
        templates=[joint(p) for p in external[side]]
        admitted=[]
        for meta,mode in sorted(candidates,key=lambda q:-q[0]["n_eff"][0]):
            field=joint(mode)
            overlap=max(abs(np.vdot(v,field)) for v in templates)
            gates=dict(below_light_line=meta["n_eff"][0]<nc,pml=meta["pml"]<=.5,eigen=meta["residual"]<=1e-7,
                       passive=-mode["beta"].imag*20<=1e-5,positive_flux=meta["axial_flux"]>0,unique=overlap<.99)
            accepted=all(gates.values())
            records.append(dict(side=side,**meta,maximum_overlap=overlap,gates={k:bool(v) for k,v in gates.items()},accepted=bool(accepted)))
            if accepted:
                templates.append(field);admitted.append(mode)
        external[side].extend(admitted)
    return external,records,native_s,baseline


def case(root,span):
    folder,_,spec=original(root,span)
    all_modes,candidates,original_s,baseline=load_bases(root,span)
    controls=[r for r in json.loads(TIDY.read_bytes())["cases"] if r["transverse_window_um"]==span]
    if len(controls)!=2 or any(max(r["field_overlaps"])<.95 or r["sources"]["native_array_sha256"]!=digest(folder/"arrays.npz") for r in controls):
        raise ValueError("The external third mode was not independently field identified on both terminals.")
    cases=[]
    for added in COUNTS:
        k=3+added
        if min(map(len,all_modes))<k:
            cases.append(dict(auxiliary=added,unavailable="Insufficient independent passive candidates at either port."));continue
        bases=[side[:k] for side in all_modes];t=perf_counter()
        raw=vector_network(bases,[s["length_um"] for s in spec["sections"]])
        physical=np.r_[0:3,k:k+3]
        s=raw["S"][np.ix_(physical,physical)]
        residual=np.asarray(raw["interface_residuals"])[0,physical]
        flux=[port_powers_for_drive(bases,raw["S"],i) for i in physical]
        if added==0 and (np.max(abs(s-original_s))>1e-8 or np.max(abs(residual-np.asarray(baseline["native_continuity_residuals"])[0]))>1e-8):
            raise ValueError("The physical three-mode scattering or native continuity identity changed.")
        gates=[]
        for i,v in enumerate(residual):
            mode=baseline["modes"][i//3][i%3]
            gates.append(dict(continuity=bool(v<=.1),pml=mode["pml_intensity_fraction"]<=.005,
                              eigen=mode["residual"]<=1e-7,flux=flux[i]["unaccounted"]>=-.02))
        cases.append(dict(auxiliary=added,S_re=s.real.tolist(),S_im=s.imag.tolist(),continuity=residual.tolist(),
                          signed_flux=flux,gates=gates,native_seconds=perf_counter()-t))
    return dict(window_um=span,external_fields_sha256=digest(folder/"arrays.npz"),candidates=candidates,steps=cases,
                source_sha256={p.name:digest(p) for p in sorted((root/"radiation-basis"/f"w{span}").glob("*.json"))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("acquire","measure"))
    parser.add_argument("root",type=Path)
    parser.add_argument("span",choices=(6.,7.5),type=float)
    args=parser.parse_args()
    if args.operation=="acquire":acquire(args.root,args.span)
    else:write(args.root/"radiation-basis"/f"w{args.span}-measure.json",case(args.root,args.span))

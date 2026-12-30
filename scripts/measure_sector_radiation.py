"""Acquire and test independently eligible true open Maxwell modes in the weak-guide mirror sector."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from backend.open_vector_modes import solve_vector_section
from backend.vector_eme_evidence import original_measurement_bytes
from backend.vector_eme import port_power
from scripts.measure_complete_radiation_pool import digest,evaluate,matrix,parity
from scripts.probe_open_radiation_basis import joint,load_bases,original

SECTOR="even-even"
SHIFTS=(.035,.105,.25)
PROTOCOL=Path("docs/verification/vector-eme-mirror-sector-protocol.json")
PREVIOUS=Path("docs/verification/vector-eme-radiation-completeness.json")


def acquire(raw,span,*,protocol=PROTOCOL,folder_name="mirror-radiation",offsets=SHIFTS):
    folder,cfg,spec=original(raw,span)
    cache=raw/folder_name/f"w{span}"
    cache.mkdir(parents=True,exist_ok=True)
    for side,section in enumerate(spec["sections"]):
        geometry={key:section[key] for key in ("size_um","center_um","index")}
        for offset in offsets:
            stamp=cache/f"side{side}-offset{offset}.json";fields=stamp.with_suffix(".npz")
            binding=dict(protocol_sha256=digest(protocol),prior_port_fields=digest(folder/"arrays.npz"),
                    full_operator_sha256=digest(Path("backend/open_vector_modes.py")),side=side,window_um=span,
                    target_n=cfg["background_index"]-offset,sector=SECTOR,requested_bands=6)
            if stamp.exists():
                saved=json.loads(stamp.read_bytes())
                if saved["binding"]!=binding or "fields_sha256" in saved and digest(fields)!=saved["fields_sha256"]:
                    raise ValueError("Measured mirror-sector source changed.")
                continue
            start=perf_counter()
            try:
                modes=solve_vector_section(geometry,span_um=spec["span_um"],grid=spec["grid"],wavelength_um=1.55,
                    background_index=spec["background_index"],pml_um=.75,guess_index=binding["target_n"],mode_count=6,mirror_sector=SECTOR)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                report=dict(binding=binding,error=str(exc),seconds=perf_counter()-start)
            else:
                samples=[dict(n=[m["n_eff"].real,m["n_eff"].imag],full_eigen_residual=m["residual"],
                    native_power=port_power([m],np.ones(1)),pml=m["pml_fraction"],physical_parity=parity(m,span,.75),
                    operator=m["transverse_mirror"]) for m in modes]
                np.savez_compressed(fields,E=np.array([m["E"] for m in modes]),H=np.array([m["H"] for m in modes]),
                                    beta=np.array([m["beta"] for m in modes]))
                report=dict(binding=binding,fields_sha256=digest(fields),modes=samples,seconds=perf_counter()-start)
            temp=stamp.with_name(stamp.name+".part")
            temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");temp.replace(stamp)
            print(span,side,offset,report.get("error","six native modes"),round(report["seconds"],2),flush=True)


def previously_added(raw,window):
    span=window["span_um"];cache=raw/"mirror-radiation"/f"w{span}"
    expected={(s["side"],s["offset"]):s for s in window["sources"]}
    added=[[],[]]
    for side,records in enumerate(window["candidate_measurements"]):
        arrays={}
        for r in records:
            if not r["accepted"]:continue
            offset,i=r["offset"],r["band"]-1
            if offset not in arrays:
                file=cache/f"side{side}-offset{offset}.json";z=file.with_suffix(".npz")
                if digest(file)!=expected[side,offset]["receipt_sha256"] or digest(z)!=expected[side,offset]["fields_sha256"]:
                    raise ValueError("A previously admitted symmetry-selected native field changed.")
                with np.load(z,allow_pickle=False) as native:
                    arrays[offset]=tuple(native[n] for n in ("E","H","beta"))
            e,h,beta=arrays[offset]
            added[side].append(dict(E=e[i],H=h[i],beta=beta[i],dA=1/20**2))
    return added


def reduce_window(raw,baseline,*,previous_sector=None,folder_name="mirror-radiation",offsets=SHIFTS,counts=(2,4,8)):
    span=baseline["span_um"]
    prior,_,_,_=load_bases(raw,span);base=min(map(len,prior))
    basis=[side[:base] for side in prior]
    independent=[list(side) for side in prior]
    if previous_sector is not None:
        physical=previously_added(raw,previous_sector)
        common=min(map(len,physical))
        for side in (0,1):
            basis[side].extend(physical[side][:common]);independent[side].extend(physical[side])
        base+=common
    samples=[]
    source=json.loads((raw/"recovered"/f"w{span}-p0.75"/"config.json").read_bytes())
    light=source["background_index"]
    cache=raw/folder_name/f"w{span}"
    sources=[]
    for side in (0,1):
        pool=[]
        for offset in offsets:
            receipt=cache/f"side{side}-offset{offset}.json"
            item=json.loads(receipt.read_bytes());sources.append(dict(side=side,offset=offset,receipt_sha256=digest(receipt),
                **{k:v for k,v in item.items() if k in ("binding","seconds","error","fields_sha256")}))
            if "error" in item:continue
            archive=receipt.with_suffix(".npz")
            if digest(archive)!=item["fields_sha256"]:raise ValueError("A restriction-produced native field changed.")
            with np.load(archive,allow_pickle=False) as a:
                for i,desc in enumerate(item["modes"]):
                    pool.append((desc,offset,i,dict(E=a["E"][i],H=a["H"][i],beta=a["beta"][i],dA=1/20**2)))
        # Search independence against all originally admitted physical and radiation fields on this side.
        templates=[joint(m) for m in independent[side]]
        measured=[]
        for desc,offset,i,field in sorted(pool,key=lambda sample:-sample[0]["n"][0]):
            vec=joint(field);score=float(max(abs(np.vdot(v,vec)) for v in templates))
            gates=dict(below_light=desc["n"][0]<light,positive=desc["native_power"]>0,eigen=desc["full_eigen_residual"]<=1e-7,
                       pml=desc["pml"]<=.5,passive=-field["beta"].imag*20<=1e-5,novel=score<.99,
                       parity=min(desc["physical_parity"])>=.95,invariant=desc["operator"]["full_operator_invariance_error"]<=1e-10)
            accepted=all(gates.values())
            if accepted:basis[side].append(field);templates.append(vec)
            measured.append(dict(**desc,offset=offset,band=i+1,max_overlap=score,accepted=accepted,gates={k:bool(v) for k,v in gates.items()}))
        samples.append(measured)
    max_extra=min(map(len,basis))-base
    anchor=(previous_sector["measurements"] if previous_sector is not None else baseline["steps"])[-1]
    if anchor.get("error") or anchor["auxiliary"]!=base-3:
        raise ValueError("The previous complete radiation pool is unavailable.")
    h=next(p for p in anchor["planes"] if p["half_length_um"]==20)
    stored=dict(S_re=h["S_re"],S_im=h["S_im"],continuity=[m["reciprocal"] for m in anchor["field_bounds"]])
    steps=[]
    for count in sorted({0,max_extra,*[k for k in counts if k<=max_extra]}):
        try:r=evaluate(basis,base-3+count,span,stored if count==0 else None)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            steps.append(dict(new_modes=count,error=str(exc)));continue
        r["new_modes"]=count
        if steps and "planes" in steps[-1]:
            for a,b in zip(r["planes"],steps[-1]["planes"]):
                change=matrix(a)-matrix(b);checks=[]
                for i in range(6):
                    dt,dr=float(abs(change[(i+3)%6,i])),float(abs(change[i,i]))
                    checks.append(dict(t_change=dt,r_change=dr,successive_stability=dt<=.02 and dr<=.02,
                           continuity=r["field_bounds"][i]["reciprocal"]<=.10,flux=a["signed_flux"][i]["unaccounted"]>=-.02))
                a["successive_checks"]=checks
        steps.append(r)
    return dict(span_um=span,original_common_auxiliary=base-3,sources=sources,candidate_measurements=samples,
                new_admitted_per_side=[len(p)-base for p in basis],measurements=steps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("acquire","reduce"));p.add_argument("raw",type=Path)
    p.add_argument("--window",type=float,choices=(6.,7.5));p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.operation=="acquire":
        if a.window is None:p.error("A physical transverse window is required.")
        acquire(a.raw,a.window)
    else:
        if a.output is None:p.error("Select the public compact result path.")
        previous_bytes=original_measurement_bytes(PREVIOUS)
        previous=json.loads(previous_bytes)
        report=dict(protocol_sha256=digest(PROTOCOL),previous_pool_sha256=sha256(previous_bytes).hexdigest(),
                    windows=[reduce_window(a.raw,w) for w in previous["windows"]])
        a.output.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

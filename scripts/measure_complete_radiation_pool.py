"""Evaluate all previously admitted independent modes at the finite open silicon junction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from backend.vector_eme import _interface,port_powers_for_drive
from scripts.measure_junction_lower_bound import analyze
from scripts.probe_open_radiation_basis import load_bases


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def parity(field,span,pml):
    native=(field["E"][1],field["E"][2],field["H"][1],field["H"][2])
    n=native[0].shape[0];idx=np.arange(n);node=(idx-n/2)*span/n
    # Ey, Ez, Hy and Hz lie on distinct transverse Yee edges.
    stagger=((1,0),(0,1),(0,1),(1,0))
    transforms=((-1,1,1,-1),(1,-1,-1,1))
    scores=[]
    for axis in range(2):
        numerator=np.zeros(2,complex);norm=np.zeros(2)
        for j,v in enumerate(native):
            y,z=np.meshgrid(node+stagger[j][0]*span/(2*n),node+stagger[j][1]*span/(2*n),indexing="ij")
            roi=(abs(y)<=span/2-pml-.1)&(abs(z)<=span/2-pml-.1)
            reverse=(-idx-stagger[j][axis])%n
            mirror=transforms[axis][j]*np.take(v,reverse,axis=axis)
            numerator[j//2]+=np.vdot(v[roi],mirror[roi]);norm[j//2]+=np.vdot(v[roi],v[roi]).real
        scores.append(float(np.mean(numerator/norm).real))
    return scores


def evaluate(bases,count,span,expected=None):
    start=perf_counter()
    k=3+count;sub=[side[:k] for side in bases]
    selected=[0,1,2,k,k+1,k+2]
    S,residual=_interface(*sub,"reciprocal")
    lower=analyze(sub,residual[selected],20,span,.75,count)
    beta=np.array([m["beta"] for section in sub for m in section])
    planes=[]
    for length in (0.,1.25,20.):
        if np.max(-beta.imag*length)>1e-5:raise ValueError("Active propagation in a passive native branch.")
        phase=np.exp(1j*beta*length)
        signed=S*phase[:,None]*phase[None,:]
        physical=signed[np.ix_(selected,selected)]
        flux=[port_powers_for_drive(sub,signed,i) for i in selected]
        planes.append(dict(half_length_um=length,S_re=physical.real.tolist(),S_im=physical.imag.tolist(),signed_flux=flux))
        if expected is not None and length==20.:
            prior=np.array(expected["S_re"])+1j*np.array(expected["S_im"])
            if max(abs(physical-prior).ravel())>1e-8 or max(abs(residual[selected]-expected["continuity"]))>1e-8:
                raise ValueError("Direct phase propagation does not reproduce the original native physical channels.")
    return dict(auxiliary=count,planes=planes,field_bounds=lower["physical_inputs"],
                lower_bound_control={key:lower[key] for key in ("rank","columns","max_QR_SVD_error","max_relative_orthogonality_error")},
                seconds=perf_counter()-start)


def matrix(p):
    return np.array(p["S_re"])+1j*np.array(p["S_im"])


def run(root,prior,protocol):
    original=json.loads(prior.read_bytes());windows=[]
    for snapshot in original["measured"]:
        span=snapshot["window_um"];basis,candidates,_,_=load_bases(root,span)
        sources={p.name:digest(p) for p in sorted((root/"radiation-basis"/f"w{span}").glob("*.json"))}
        if sources!=snapshot["source_sha256"] or candidates!=snapshot["candidates"]:
            raise ValueError("The original candidate identities, source or admissions changed.")
        parities=[[parity(m,span,.75) for m in side] for side in basis]
        last=max(r["auxiliary"] for r in snapshot["steps"] if "S_re" in r)
        highest=min(map(len,basis))-3
        counts=sorted({last,*[n for n in (3,12,highest) if last<n<=highest]})
        steps=[]
        for c in counts:
            prev=next((r for r in snapshot["steps"] if "S_re" in r and r["auxiliary"]==c),None)
            try:
                result=evaluate(basis,c,span,prev)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                # Preserve a native rank or numerical admission failure at its registered count.
                result=dict(auxiliary=c,error=str(exc))
            result["matching_weak_sector"]=[]
            for side in parities:
                phys=np.asarray(side[2])
                scores=np.asarray(side[3:3+c])
                result["matching_weak_sector"].append(int(np.count_nonzero(
                    (np.abs(scores)>=.95).all(axis=1)&(np.sign(scores)==np.sign(phys)).all(axis=1))) if min(abs(phys))>=.95 else None)
            if steps and "planes" in steps[-1] and "planes" in result:
                previous=steps[-1]
                for v,u in zip(result["planes"],previous["planes"]):
                    S,T=map(matrix,(v,u))
                    by_port=[]
                    for i in range(6):
                        j=(i+3)%6
                        dt,dr=map(float,(abs(S[j,i]-T[j,i]),abs(S[i,i]-T[i,i])))
                        by_port.append(dict(complex_through_change=dt,complex_reflect_change=dr,
                            continuity=result["field_bounds"][i]["reciprocal"]<=.10,
                            excess_flux=v["signed_flux"][i]["unaccounted"]>=-.02,successive_complex=dt<=.02 and dr<=.02))
                    v["successive_physical_checks"]=by_port
            steps.append(result)
        windows.append(dict(span_um=span,admitted_by_side=[len(b)-3 for b in basis],signed_yz_mirror_overlaps=parities,
                            external_fields_sha256=snapshot["external_fields_sha256"],steps=steps))
    return dict(protocol_sha256=digest(protocol),original_native_radiation_source_sha256=digest(prior),windows=windows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","existing","protocol","output"):parser.add_argument(name,type=Path)
    a=parser.parse_args()
    a.output.write_text(json.dumps(run(a.raw,a.existing,a.protocol),separators=(",",":"),allow_nan=False)+"\n")

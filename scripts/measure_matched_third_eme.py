"""Acquire six independent r32 native open physical branches and compare signed step matrices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from backend.open_vector_modes import solve_vector_section
from backend.vector_eme import port_power,port_powers_for_drive,vector_network

PROTOCOL=Path("docs/verification/vector-eme-matched-third-r32-protocol.json")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def signed_samples(e,h,coords):
    n=e.shape[-1];step=6./n;nodes=(np.arange(n)-n/2)*step;half=nodes+step/2
    y,z=np.meshgrid(coords,coords,indexing="ij");points=np.stack((y,z),axis=-1)
    f=[RegularGridInterpolator(axes,v)(points) for axes,v in zip(
           ((half,nodes),(nodes,half),(nodes,half),(half,nodes)),(e[1],e[2],h[1],h[2]))]
    e,h=np.array(f[:2]).ravel(),np.array(f[2:]).ravel()
    return np.r_[e/np.linalg.norm(e),h/np.linalg.norm(h)]/np.sqrt(2)


def pair(x):
    return [float(x.real),float(x.imag)]


def record(span,native):
    start=perf_counter()
    run=vector_network(native,[span,span])
    return dict(plane_um=span,S_re=run["S"].real.tolist(),S_im=run["S"].imag.tolist(),
                signed_flux=[port_powers_for_drive(native,run["S"],p) for p in range(6)],
                continuity=run["interface_residuals"][0].tolist(),seconds=perf_counter()-start)


def run(raw,original):
    raw.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((original/"config.json").read_bytes())
    if cfg["resolution"]!=24 or cfg["pml_um"]!=.5 or cfg["geometry"]["domain"]["y"]!=6. or cfg["mode_count"]!=3:
        raise ValueError("The original open EME branch reference changed.")
    with np.load(original/"arrays.npz",allow_pickle=False) as a:
        E,H,beta,stored=(a[n] for n in ("E","H","beta","S"))
    old=[[dict(E=E[i,j],H=H[i,j],beta=beta[0,i,j],dA=1/24**2) for j in range(3)] for i in range(2)]
    baseline=vector_network(old,[20.,20.])["S"]
    err=float(np.max(abs(stored[0]-baseline)))
    if err>1e-10:raise ValueError("Original signed matrix lost its physical branch reference.")
    coords=np.arange(-50,51)/20
    measured=[];basis=[]
    for side,obj in enumerate(cfg["geometry"]["objects"]):
        ref=[signed_samples(p["E"],p["H"],coords) for p in old[side]]
        ports=[]
        for ordinal in range(3):
            name=f"side{side}-mode{ordinal+1}"
            folder=raw/name;folder.mkdir(exist_ok=True)
            meta=folder/"receipt.json";arrays=folder/"fields.npz"
            shift=float(beta[0,side,ordinal].real*1.55/(2*np.pi))+.001
            binding=dict(protocol_sha256=digest(PROTOCOL),original_fields_sha256=digest(original/"arrays.npz"),
                         script_sha256=digest(Path(__file__)),operator_sha256=digest(Path("backend/open_vector_modes.py")),
                         shift=shift,side=side,mode=ordinal+1)
            if meta.exists():
                r=json.loads(meta.read_bytes())
                if r["binding"]!=binding or ("arrays_sha256" in r and r["arrays_sha256"]!=digest(arrays)):
                    raise ValueError("A stored fine native field or source changed.")
            else:
                step=perf_counter()
                try:
                    m,=solve_vector_section(dict(size_um=[obj["size"]["y"],obj["size"]["z"]],center_um=[0.,0.],
                                        index=[obj["refractive_index"],0.]),span_um=[6.,6.],grid=[192,192],
                            wavelength_um=1.55,background_index=[cfg["background_index"],cfg["background_k"]],
                            pml_um=.5,guess_index=shift,mode_count=1,single_mode_refinement=True)
                except (ValueError,RuntimeError) as exc:
                    r=dict(binding=binding,error=str(exc),seconds=perf_counter()-step)
                else:
                    field=signed_samples(m["E"],m["H"],coords);score=[np.vdot(v,field) for v in ref]
                    mags=list(map(float,np.abs(score)));margin=mags[ordinal]-max(v for j,v in enumerate(mags) if j!=ordinal)
                    gauge=np.exp(-1j*np.angle(score[ordinal]))
                    flux=port_power([m],np.ones(1))
                    gates=dict(identity=mags[ordinal]>=.95 and margin>=.05,flux=flux>0,absorber=m["pml_fraction"]<=.005,
                               eigen=m["residual"]<=1e-7,passive=-m["beta"].imag*20<=1e-5)
                    np.savez_compressed(arrays,E=m["E"],H=m["H"],beta=np.array(m["beta"]))
                    r=dict(binding=binding,arrays_sha256=digest(arrays),native_n=pair(m["n_eff"]),original_n=pair(beta[0,side,ordinal]*1.55/(2*np.pi)),
                           native_flux=flux,native_eigen_residual=m["residual"],native_PML_intensity_fraction=m["pml_fraction"],
                           all_mode_overlaps=mags,identity_margin=margin,phase_gauge=pair(gauge),gates={k:bool(v) for k,v in gates.items()},
                           seconds=perf_counter()-step)
                meta.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
            measured.append(r)
            print(name,r.get("native_n"),r.get("gates",{}),r["seconds"],flush=True)
            if "arrays_sha256" in r:
                with np.load(arrays,allow_pickle=False) as native:
                    ph=complex(*r["phase_gauge"])
                    ports.append(dict(E=native["E"]*ph,H=native["H"]*ph,beta=complex(native["beta"]),dA=1/32**2))
        basis.append(ports)
    result=dict(protocol_sha256=digest(PROTOCOL),original_matrix_sha256=digest(original/"arrays.npz"),
                original_matrix_reconstruction_error=err,grid=[192,192],native_modes=measured,measured=[])
    if not all(r.get("gates",{}).get("identity") and r["gates"]["flux"] for r in measured):
        result["withheld"]="One or more native fields could not be identified as the original physical branch."
        return result
    for length in (0.,1.,1.25,20.):
        before=vector_network(old,[length,length])["S"]
        try: step=record(length,basis)
        except (ValueError,RuntimeError) as exc:
            result["measured"].append(dict(plane_um=length,error=str(exc)));continue
        s=np.array(step["S_re"])+1j*np.array(step["S_im"]);ports=[]
        for j in range(6):
            opposite=(j+3)%6;dt=float(abs(s[opposite,j]-before[opposite,j]));dr=float(abs(s[j,j]-before[j,j]))
            p=step["signed_flux"][j];valid=all(measured[j]["gates"].values())
            ports.append(dict(port_index=j,through_delta=dt,reflection_delta=dr,
                         native_port=valid,continuity=step["continuity"][j]<=.10,excess_flux=p["unaccounted"]>=-.02,
                         mesh_complex_stability=dt<=.02 and dr<=.02))
        step["port_checks"]=ports;result["measured"].append(step)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for q in ("raw","original","output"):parser.add_argument(q,type=Path)
    a=parser.parse_args();a.output.write_text(json.dumps(run(a.raw,a.original),separators=(",",":"),allow_nan=False)+"\n")

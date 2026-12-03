"""Measure the attainable local E/H continuity of fixed native open-guide mode spaces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from backend.vector_eme import _interface
from scripts.probe_open_radiation_basis import load_bases

ROOT=Path("docs/verification")
NAMES=("Ey","Ez","Hy","Hz")
REGIONS=("common_silicon","wide_only_shoulder","near_cladding","outer_cladding","PML")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def masks(span,cells,pml):
    node=(np.arange(cells)-cells/2)*(span/cells)
    half=node+span/(2*cells)
    out=[]
    for axes in ((half,node),(node,half),(node,half),(half,node)):
        y,z=map(np.abs,np.meshgrid(*axes,indexing="ij"))
        silicon=(y<=.25)&(z<=.11)
        core=silicon&(y<=.23)
        near=(y<=.55)&(z<=.41)&~silicon
        boundary=(y>=span/2-pml)|(z>=span/2-pml)
        out.append(np.stack((core,silicon&~core,near,~(silicon|near|boundary),boundary)))
    groups=np.stack(out)
    if not np.all(groups.sum(axis=1)==1):
        raise ValueError("Regions do not form a full disjoint native-grid partition.")
    return groups


def partition(vector,groups):
    field=np.abs(vector.reshape(groups.shape[0],*groups.shape[2:]))**2
    total=field.sum()
    components=field.sum(axis=(1,2))/total
    region=(groups*field[:,None]).sum(axis=(0,2,3))/total
    if abs(region.sum()-1)>1e-9 or abs(components.sum()-1)>1e-9:
        raise ValueError("An unaccounted continuity component or physical region remains.")
    return dict(by_component=dict(zip(NAMES,components.tolist())),by_region=dict(zip(REGIONS,region.tolist())))


def analyze(bases,expected,mesh,span,pml,auxiliary):
    start=perf_counter()
    k=len(bases[0])
    physical=[0,1,2,k,k+1,k+2]
    tangential=[]
    for kind in ("E","H"):
        surfaces=[np.column_stack([m[kind][1:].reshape(-1) for m in side]) for side in bases]
        scale=np.sqrt(sum(np.vdot(f,f).real for f in surfaces))
        tangential.append([f/scale for f in surfaces])
    (el,er),(hl,hr)=tangential
    A=np.block([[el,-er],[-hl,-hr]])
    B=np.block([[-el,er],[-hl,-hr]])[:,physical]
    norms=np.linalg.norm(B,axis=0)
    scattering,_=_interface(*bases,"reciprocal")
    actual=A@scattering[:,physical]-B
    original=np.linalg.norm(actual,axis=0)/norms
    if not np.allclose(original,expected,rtol=1e-9,atol=1e-12):
        raise ValueError("Directly summed tangential fields do not reproduce the original physical residual.")
    Q,_=np.linalg.qr(A,mode="reduced")
    orthogonal=B-Q@(Q.conj().T@B)
    bound=np.linalg.norm(orthogonal,axis=0)/norms
    orthogonality=np.linalg.norm(Q.conj().T@orthogonal,axis=0)/norms
    coeff,_,rank,sv=np.linalg.lstsq(A,B,rcond=1e-11)
    svd_norm=np.linalg.norm(A@coeff-B,axis=0)/norms
    if (rank!=A.shape[1] or np.max(np.abs(bound-svd_norm))>1e-9 or max(orthogonality)>1e-10 or
            np.any(bound>original+1e-9)):
        raise ValueError("Rank, minimum-residual or independent orthogonality control failed.")
    groups=masks(span,bases[0][0]["E"].shape[-1],pml)
    physical_sites=groups.sum(axis=(0,2,3)).tolist()
    rows=[]
    for i in range(6):
        row=dict(input_width_nm=500 if i<3 else 460,mode=i%3+1,reciprocal=float(original[i]),
                 best_possible=float(bound[i]),gate_attainable=bool(bound[i]<=.10))
        if i%3==2:
            row["original_mismatch"]=partition(actual[:,i],groups)
            row["irreducible_mismatch"]=partition(orthogonal[:,i],groups)
        rows.append(row)
    return dict(mesh=mesh,window_um=span,PML_um=pml,auxiliary=auxiliary,physical_inputs=rows,rank=int(rank),
                columns=A.shape[1],singular_ratio=float(sv[-1]/sv[0]),max_QR_SVD_error=float(max(abs(bound-svd_norm))),
                max_relative_orthogonality_error=float(max(orthogonality)),native_samples_by_region=dict(zip(REGIONS,physical_sites)),
                wall_seconds=perf_counter()-start)


def run(raw,original,matched,radiation):
    fine=json.loads(matched.read_bytes())
    if digest(original/"arrays.npz")!=fine["original_matrix_sha256"]:
        raise ValueError("Independent fine fields reference another original signed guide.")
    coarse=json.loads((original/"metadata.json").read_bytes())
    with np.load(original/"arrays.npz",allow_pickle=False) as fields:
        e,h=fields["E"],fields["H"]
        bases=[[dict(E=e[i,j],H=h[i,j],dA=1/24**2) for j in range(3)] for i in range(2)]
    cases=[analyze(bases,coarse["wavelengths"][0]["native_continuity_residuals"][0],24,6.,.5,0)]
    bases=[[],[]]
    for item in fine["native_modes"]:
        binding=item["binding"];side=binding["side"];mode=binding["mode"]
        filename=raw/"eme-r32"/f"side{side}-mode{mode}"/"fields.npz"
        if digest(filename)!=item["arrays_sha256"] or not item["gates"]["identity"]:
            raise ValueError("An original physically identified fine mode changed.")
        with np.load(filename,allow_pickle=False) as z:
            gauge=complex(*item["phase_gauge"])
            bases[side].append(dict(E=z["E"]*gauge,H=z["H"]*gauge,dA=1/32**2))
    expected=next(d["continuity"] for d in fine["measured"] if d["plane_um"]==0.)
    cases.append(analyze(bases,expected,32,6.,.5,0))
    larger=json.loads(radiation.read_bytes())
    for w in larger["measured"]:
        span=w["window_um"]
        if w["external_fields_sha256"]!=digest(raw/"recovered"/f"w{span}-p0.75"/"arrays.npz"):
            raise ValueError("Recovered physical terminal source changed.")
        basis,_,_,_=load_bases(raw,span)
        for item in w["steps"]:
            if "continuity" not in item:continue
            n=item["auxiliary"]
            cases.append(analyze([p[:3+n] for p in basis],item["continuity"],20,span,.75,n))
    return dict(protocol_sha256=digest(ROOT/"vector-eme-junction-lower-bound-protocol.json"),
                matched_EME_sha256=digest(matched),radiation_basis_sha256=digest(radiation),coarse_fields_sha256=digest(original/"arrays.npz"),
                coarse_metadata_sha256=digest(original/"metadata.json"),cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","original","measured_mesh","radiation","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    a.output.write_text(json.dumps(run(a.raw,a.original,a.measured_mesh,a.radiation),separators=(",",":"),allow_nan=False)+"\n")

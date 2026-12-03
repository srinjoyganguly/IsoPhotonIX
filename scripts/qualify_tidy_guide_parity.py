"""Recover quasi-TM identity using the actual mirror symmetries of a centered rectangular guide."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver
from check_open_lossy_tidy import CLAD,CORE,K0,POINTS,WAVE,boundaries,native,overlap,sha

PROTOCOL=Path("docs/verification/vector-lossy-parity-protocol.json")


def acquire(raw, basis, offset, extinction):
    cfg=dict(offset=offset,k=extinction,resolution=40,td=td.__version__,protocol_sha256=sha(PROTOCOL),script_sha256=sha(Path(__file__)))
    folder=raw/f"offset{offset}-k{extinction}"
    folder.mkdir(exist_ok=True,parents=True)
    archive,marker=folder/"fields.npz",folder/"receipt.json"
    if marker.is_file():
        r=json.loads(marker.read_bytes())
        if r["config"]!=cfg or r["fields_sha256"]!=sha(archive):
            raise ValueError("Completed symmetry-reduced measurement changed.")
        return r
    if archive.is_file():
        raise ValueError("Uncertified local field archive exists.")
    y,z=(boundaries(face+offset/40,3.,40) for face in (.25,.11))
    freq=td.C_0/WAVE
    sim=td.Simulation(size=(.2,3.,3.),run_time=1e-12,medium=td.Medium(permittivity=CLAD**2),
        structures=[td.Structure(geometry=td.Box(size=(td.inf,.5,.22)),medium=td.Medium.from_nk(n=CORE,k=extinction,freq=freq))],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05),grid_y=td.CustomGridBoundaries(coords=y),grid_z=td.CustomGridBoundaries(coords=z)),
        symmetry=(0,1,-1),boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    solver=ModeSolver(simulation=sim,plane=td.Box(size=(0.,3.,3.)),freqs=[freq],
        mode_spec=td.ModeSpec(num_modes=3,target_neff=1.8,precision="double",num_pml=(16,16)))
    start=perf_counter();solved=solver.solve();wall=perf_counter()-start
    fields=[]
    for i in range(3):
        transverse=[]
        for name in ("Ey","Ez","Hy","Hz"):
            q=getattr(solved,name).isel(x=0,f=0,mode_index=i).transpose("y","z")
            transverse.append(RegularGridInterpolator((q.y.values,q.z.values),q.values,bounds_error=True)(POINTS))
        fields.append(np.stack(transverse))
    indices=solved.n_complex.values.ravel();n,reference,native_sha=native(basis,40,extinction)
    scores=np.array([overlap(q,reference) for q in fields]);order=np.argsort(scores)[::-1];idx=int(order[0])
    gap=float(scores[idx]-scores[order[1]])
    if len(indices)!=3 or not np.isfinite(fields).all() or not np.isfinite(indices).all() or not np.isfinite(scores).all():
        raise ValueError("Local mirror solver returned an incomplete electromagnetic basis.")
    np.savez_compressed(archive,tangential_EH=fields,n_eff=indices,y_um=POINTS[:,0,0],z_um=POINTS[0,:,1],
                        y_boundaries=y,z_boundaries=z)
    row=dict(config=cfg,n_eff=[[float(v.real),float(v.imag)] for v in indices],overlaps=scores.tolist(),selected_candidate=idx,
        identity_pass=bool(scores[idx]>=.95 and gap>=.05),margin=gap,native_n=[float(n.real),float(n.imag)],native_sha256=native_sha,
        fields_sha256=sha(archive),cpu_wall_s=wall)
    marker.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(offset,extinction,indices[idx],scores[idx],gap,round(wall,2),flush=True)
    return row


def compare(raw,basis,full):
    original=json.loads(full.read_bytes())
    control=next(g for g in original["cases"] if g["resolution"]==40 and g["grid_offset_cells"]==0)
    rows=[]
    for offset in (0.,-.25,.25):
        measurements=[acquire(raw,basis,offset,k) for k in (0.,.001)]
        local=[complex(*m["n_eff"][m["selected_candidate"]]) for m in measurements]
        prior=[complex(*m["native_n"]) for m in measurements]
        alpha=2*K0*(local[1].imag-local[0].imag);native_loss=2*K0*(prior[1].imag-prior[0].imag)
        rows.append(dict(grid_offset_cells=offset,resolution=40,measurements=measurements,
            real_index=float(local[0].real),incremental_power_attenuation_per_um=float(alpha),
            identity_pass=all(m["identity_pass"] for m in measurements),
            relative_real_index_error=float(abs(prior[0].real/local[0].real-1)),relative_attenuation_error=float(abs(native_loss/alpha-1))))
    delta_n=abs(rows[0]["real_index"]/control["real_index"]-1)
    delta_a=abs(rows[0]["incremental_power_attenuation_per_um"]/control["incremental_power_attenuation_per_um"]-1)
    return dict(protocol_sha256=sha(PROTOCOL),full_domain_sha256=sha(full),cases=rows,neutral_symmetry_control=dict(
        relative_real_index_change=delta_n,relative_incremental_loss_change=delta_a,
        passed=rows[0]["identity_pass"] and control["identity_pass"] and delta_n<=1e-5 and delta_a<=1e-3))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","native","full","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--acquire-only",action="store_true",help="Acquire the registered six stages before the full-domain report is assembled.")
    args=parser.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    args.raw.mkdir(exist_ok=True,parents=True)
    with (args.raw/".acquisition.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.acquire_only:
            for offset in (0.,-.25,.25):
                for k in (0.,.001):
                    acquire(args.raw,args.native,offset,k)
        else:
            args.output.write_text(json.dumps(compare(args.raw,args.native,args.full),separators=(",",":"),allow_nan=False)+"\n")

"""Independent Tidy3D modal matrix using a shared physical laminate tensor at audited Yee sites."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver

from check_open_lossy_tidy import CLAD, CORE, K0, POINTS, WAVE, native, overlap, sha

PROTOCOL = Path("docs/verification/vector-lossy-shared-tensor-protocol.json")


def fill_fraction(sites, half_width, cell):
    lower = np.maximum(-half_width, sites-cell/2)
    upper = np.minimum(half_width, sites+cell/2)
    return np.clip((upper-lower)/cell, 0, 1)


def laminate(axis, y, z, cell, core):
    fy = fill_fraction(y, .25, cell)[:,None]
    fz = fill_fraction(z, .11, cell)[None,:]
    oxide = CLAD**2
    if axis == "Ex":
        return oxide + fy*fz*(core-oxide)
    if axis == "Ey":
        return (1-fz)*oxide + fz/(fy/core+(1-fy)/oxide)
    return (1-fy)*oxide + fy/(fz/core+(1-fz)/oxide)


def audit_and_solve(raw, basis, res, extinction):
    config = dict(resolution=res, extinction=extinction, version=td.__version__,
        source_sha256=sha(Path(__file__)), protocol_sha256=sha(PROTOCOL))
    folder = raw/f"r{res}-k{extinction}"
    folder.mkdir(parents=True, exist_ok=True)
    marker, archive = folder/"receipt.json", folder/"fields.npz"
    if marker.exists():
        saved = json.loads(marker.read_bytes())
        if saved["config"] != config or saved["fields_sha256"] != sha(archive):
            raise ValueError("Existing shared-tensor acquisition identity changed.")
        return saved
    if archive.exists():
        raise ValueError("Uncertified Tidy3D field archive exists.")
    cell, freq = 1/res, td.C_0/WAVE
    core = complex(CORE, extinction)**2
    boundaries = np.linspace(-1.5, 1.5, 3*res+1)
    grid = td.GridSpec(grid_x=td.UniformGrid(dl=.05),
        grid_y=td.CustomGridBoundaries(coords=boundaries), grid_z=td.CustomGridBoundaries(coords=boundaries))
    template = td.Simulation(size=(.2,3.,3.), grid_spec=grid, medium=td.Medium(permittivity=CLAD**2),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()), run_time=1e-12)
    spec = td.ModeSpec(num_modes=3,target_neff=2.0,precision="double",num_pml=(math.ceil(.4*res),)*2)
    blank = ModeSolver(simulation=template,plane=td.Box(size=(0,3.,3.)),mode_spec=spec,freqs=[freq])
    diagonal, expected, coords = {}, {}, {}
    for axis,tensor_key in (("Ex","xx"),("Ey","yy"),("Ez","zz")):
        position = template.epsilon_on_grid(blank._solver_grid, axis, freq).isel(x=0).transpose("y","z")
        y,z = position.y.values,position.z.values
        if max(np.max(np.abs(np.diff(s)-cell)) for s in (y,z)) > 1e-8:
            raise ValueError("Tidy3D tensor sampling grid is not the registered uniform lattice.")
        sample = laminate(axis,y,z,cell,core)
        expected[axis] = sample
        coords[axis] = {"x":[0.],"y":y,"z":z}
        dielectric = td.SpatialDataArray(sample[None,:,:],coords=coords[axis])
        diagonal[tensor_key] = td.CustomMedium.from_eps_raw(dielectric, freq=freq, interp_method="nearest")
    tensor = td.CustomAnisotropicMedium(**diagonal)
    sim = template.updated_copy(structures=[td.Structure(geometry=td.Box(size=(td.inf,td.inf,td.inf)), medium=tensor)])
    solver = blank.updated_copy(simulation=sim)
    diagnostics = {}
    for axis, ideal in expected.items():
        actual = sim.epsilon_on_grid(solver._solver_grid, axis, freq).isel(x=0).transpose("y","z").values
        err = np.abs(ideal-actual)
        core_bulk = ideal[np.unravel_index(np.abs(ideal-core).argmin(),ideal.shape)]
        outer_bulk = ideal[0,0]
        if err.max()>2e-5 or abs(core_bulk-core)>1e-9 or abs(outer_bulk-CLAD**2)>1e-9:
            raise ValueError(f"Actual Tidy3D constitutive {axis} grid failed comparison, max error {err.max():.8g}.")
        # Yee sites can lie on or half a cell from the origin. Compare only paired
        # coordinates present on both sides of each actual open numerical grid.
        y,z = coords[axis]["y"],coords[axis]["z"]
        paired=[]
        for dim,sites in enumerate((y,z)):
            reverse=np.array([np.argmin(abs(sites+v)) for v in sites])
            keep=np.flatnonzero(abs(sites+sites[reverse])<1e-8)
            paired.append(float(np.max(np.abs(np.take(actual,keep,axis=dim)-np.take(actual,reverse[keep],axis=dim)))))
        if max(paired)>2e-5:
            raise ValueError(f"Sampled {axis} tensor breaks expected mirror symmetry: {paired}")
        diagnostics[axis] = dict(maximum_sample_error=float(err.max()),mirror_residual=paired,
            core_bulk=[float(core_bulk.real),float(core_bulk.imag)],outer_bulk=[float(outer_bulk.real),float(outer_bulk.imag)],
            shape=list(actual.shape),boundary_sites=int(((abs(ideal-core)>1e-8)&(abs(ideal-CLAD**2)>1e-8)).sum()))
    started = perf_counter()
    solved = solver.solve()
    elapsed = perf_counter()-started
    indices = solved.n_complex.values.ravel()
    n_native, native_fields, native_digest = native(basis,res,extinction)
    fields = []
    for idx in range(len(indices)):
        sampled=[]
        for key in ("Ey","Ez","Hy","Hz"):
            field=getattr(solved,key).isel(x=0, f=0, mode_index=idx).transpose("y","z")
            sampled.append(RegularGridInterpolator((field.y.values,field.z.values),field.values,bounds_error=True)(POINTS))
        fields.append(sampled)
    scores=np.array([overlap(np.asarray(f),native_fields) for f in fields])
    if len(indices)!=3 or not np.isfinite(fields).all() or not np.isfinite(indices).all() or not np.isfinite(scores).all():
        raise ValueError("Incomplete complex modes from an independent solver.")
    order=np.argsort(scores)[::-1];idx=int(order[0]);margin=float(scores[idx]-scores[order[1]])
    np.savez_compressed(archive,tangential_EH=fields,n_eff=indices,y_um=POINTS[:,0,0],z_um=POINTS[0,:,1],
                        **{name+"_"+q:coords[name][q] for name in coords for q in ("y","z")},**expected)
    data=dict(config=config,port_tensor=diagnostics,pml_thickness_um=math.ceil(.4*res)/res,local_cpu_wall_s=elapsed,
        selected_candidate=idx,n_eff=[[float(v.real),float(v.imag)] for v in indices],overlap=scores.tolist(),
        margin=margin,identity_pass=bool(scores[idx]>=.95 and margin>=.05),native_sha256=native_digest,
        native_n=[float(n_native.real),float(n_native.imag)],fields_sha256=sha(archive))
    marker.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(res,extinction,indices[idx],scores[idx],margin,round(elapsed,2),flush=True)
    return data


def compare(raw,basis):
    rows = []
    for res in (28,40):
        pair = [audit_and_solve(raw,basis,res,k) for k in (0.,.001)]
        local = [complex(*v["n_eff"][v["selected_candidate"]]) for v in pair]
        prior = [complex(*v["native_n"]) for v in pair]
        alpha = 2*K0*(local[1].imag-local[0].imag)
        native_alpha = 2*K0*(prior[1].imag-prior[0].imag)
        delta_alpha = abs(native_alpha/alpha-1)
        delta_n = max(abs(a.real/b.real-1) for a,b in zip(prior,local))
        identity = all(v["identity_pass"] for v in pair)
        rows.append(dict(resolution=res, measurements=pair, real_index=float(local[0].real),
            incremental_power_attenuation_per_um=float(alpha),native_incremental_power_attenuation_per_um=float(native_alpha),
            relative_real_index_error=float(delta_n),relative_attenuation_error=float(delta_alpha),
            gates=dict(identity=identity,real_index=identity and delta_n<=.005,incremental_attenuation=identity and delta_alpha<=.05)))
    d_n=abs(rows[0]["real_index"]/rows[1]["real_index"]-1)
    d_a=abs(rows[0]["incremental_power_attenuation_per_um"]/rows[1]["incremental_power_attenuation_per_um"]-1)
    return dict(protocol_sha256=sha(PROTOCOL),cases=rows,mesh=dict(relative_real_index_change=d_n,
        relative_incremental_attenuation_change=d_a,pass_both=d_n<=.005 and d_a<=.03),
        scope="Independent Maxwell matrices with shared rectangular subcell material law. This deliberately matches the constitutive grid and is separate from default binary geometry.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","native","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    args.output.write_text(json.dumps(compare(args.raw,args.native),separators=(",",":"),allow_nan=False)+"\n")

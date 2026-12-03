"""Compare native exterior fields, flux and phases to independent TE interface matching."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from backend.fdfd_results import acquire, response

PROTOCOL = Path("docs/verification/fdfd-evanescent-audit-protocol.json")


def config(indices, nx, angle):
    return {
        "schema_version": 16, "study_type": "periodic-fdfd", "solver": "fdfd", "device": "cpu",
        "cells_per_period": nx, "period_um": 0.8, "top_index": indices[0], "bottom_index": indices[2],
        "incidence_deg": angle, "wavelength_um": [1.55], "field_wavelength_index": 0,
        "layers": [{"thickness_um": 0.23, "ridge_index": indices[1], "groove_index": indices[1],
                    "fill": 0.7, "centre_fraction": 0.15}],
    }


def lattice_angle(n, beta, k0, dx, dz):
    axial_squared = (k0*n)**2 - (2*math.sin(beta*dx/2)/dx)**2
    roots = np.roots([1.0, dz*dz*axial_squared - 2.0, 1.0])
    outgoing = max(roots, key=lambda z: z.imag) if axial_squared > 0 else min(roots, key=abs)
    return -1j*np.log(complex(outgoing))


def cutoff(indices, beta, k0, period, nx):
    """Classify both exteriors including every lateral diffraction order."""
    order = np.arange(-nx//2, nx//2)
    kx = beta + order*2*np.pi/period
    dx = period/nx
    for n in (indices[0], indices[-1]):
        kc = (k0*n)**2-kx**2
        kd = (k0*n)**2-(2*np.sin(kx*dx/2)/dx)**2
        if np.any(abs(kc)/(k0*n)**2 <= 1.e-11) or np.any(abs(kd)/(k0*n)**2 <= 1.e-11):
            return "grazing"
        if np.any((kc > 0) != (kd > 0)):
            return "classification disagreement"
    return None


def four_unknowns(indices, beta, k0, x, depth):
    nz = len(depth)
    dz = 2*depth[0]
    dx = x[1]-x[0]
    a, b, c = [lattice_angle(n, beta, k0, dx, dz) for n in indices]
    mat, src = [], []
    for s in (-0.5, 0.5):
        mat.append([np.exp(-1j*a*s), -np.exp(1j*b*s), -np.exp(-1j*b*s), 0.0])
        src.append(-np.exp(1j*a*s))
    for s in (nz-0.5, nz+0.5):
        mat.append([0.0, np.exp(1j*b*s), np.exp(-1j*b*s), -np.exp(1j*c*(s-nz))])
        src.append(0.0)
    r, forward, backward, t = np.linalg.solve(mat, src)
    depths = np.arange(nz)+0.5
    interior = forward*np.exp(1j*b*depths)+backward*np.exp(-1j*b*depths)
    front_ghost = np.exp(-0.5j*a)+r*np.exp(0.5j*a)
    rear_ghost = t*np.exp(0.5j*c)
    field = np.r_[front_ghost, interior, rear_ghost][:,None]*np.exp(1j*beta*x)[None,:]
    return r, t, field, np.exp(1j*c)


def continuum(indices, beta, k0, length):
    qa, qb, qc = np.sqrt(np.square(indices)-(beta/k0)**2+0j)
    r01, r12 = (qa-qb)/(qa+qb), (qb-qc)/(qb+qc)
    p = np.exp(1j*k0*qb*length)
    denominator = 1+r01*r12*p*p
    return (r01+r12*p*p)/denominator, 4*qa*qb*p/((qa+qb)*(qb+qc)*denominator)


def mutate_test(directory):
    meta = json.loads((directory/"metadata.json").read_text())
    with np.load(directory/"arrays.npz",allow_pickle=False) as src:
        original = {key: src[key] for key in src.files}
    index0 = int(np.flatnonzero(original["orders"] == 0)[0])
    # n_top=2.25 with period=.8 and negative incidence permits +1 on the front.
    other = int(np.flatnonzero(original["orders"] == 1)[0])
    observations = {}
    with tempfile.TemporaryDirectory(prefix="fdfd-archive-audit-",dir=directory.parent) as scratch:
        out = Path(scratch)
        for change in ["evanescent positive flux", "negative outgoing flux", "GPU time on CPU", "negative CPU time"]:
            record = json.loads(json.dumps(meta))
            a = dict(original)
            if change == "evanescent positive flux":
                a["power_t"] = original["power_t"].copy()
                a["power_t"][0,index0] = 5e-12
            elif change == "negative outgoing flux":
                a["power_r"] = original["power_r"].copy()
                a["power_r"][0,other] = -5e-12
            elif change == "GPU time on CPU":
                record["timings"]["cuda_event_elapsed_seconds"] = 1.0
            else:
                record["total_seconds"] = record["timings"]["synchronized_solver_wall_s"] = -1.0
            np.savez_compressed(out/"arrays.npz",**a)
            record["array_sha256"] = hashlib.sha256((out/"arrays.npz").read_bytes()).hexdigest()
            (out/"metadata.json").write_text(json.dumps(record))
            try:
                response(out, meta["config"])
            except ValueError as exc:
                observations[change] = {"rejected":True,"reason":str(exc)}
            else:
                observations[change] = {"rejected":False}
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--acquire",action="store_true")
    args = parser.parse_args()
    p = json.loads(PROTOCOL.read_text())
    args.data.mkdir(exist_ok=True,parents=True)
    cases = [(kind, ns, angle, nx) for kind,ns in p["media_front_layer_rear"].items()
             for angle in p["angles_deg"] for nx in p["meshes"]]
    for tag, transverse_index in (("critical",1.), ("near-critical",1.0001)):
        angle = math.degrees(math.asin(transverse_index/2.25))
        cases.extend((tag,(2.25,2.25,1),angle,nx) for nx in p["meshes"])
    results, products = [], {}
    k0 = 2*np.pi/p["wavelength_um"]
    for kind, indices, angle, nx in cases:
        cfg = config(indices,nx,angle)
        ident = f"{kind}-{'minus' if angle<0 else 'plus'}-{nx}"
        folder = args.data/ident
        if args.acquire:
            folder.mkdir(exist_ok=False)
            meta = acquire(cfg,folder)
            (folder/"metadata.json").write_text(json.dumps({**meta,"config":cfg},allow_nan=False))
        product = response(folder,cfg)
        meta = product["metadata"]
        sample = product["samples"][0]
        beta = k0*indices[0]*math.sin(math.radians(angle))
        expected_mask = cutoff(indices,beta,k0,p["period_um"],nx)
        row = dict(case=kind,angle_deg=angle,nx=nx,valid=sample["valid"],expected_mask=expected_mask,
                   seconds=meta["total_seconds"],sha256=meta["array_sha256"],reason=sample["reason"])
        with np.load(folder/"arrays.npz",allow_pickle=False) as a:
            if sample["valid"]:
                j = int(np.flatnonzero(a["orders"] == 0)[0])
                mr,mt = a["r"][0,j], a["t"][0,j]
                r,t,field,decay = four_unknowns(indices,beta,k0,a["x_um"],a["depth_um"])
                cr,ct = continuum(indices,beta,k0,p["thickness_um"])
                row.update(r=[mr.real,mr.imag],t=[mt.real,mt.imag],R=sample["R"],T=sample["T"],
                           zeroth_power_t=float(a["power_t"][0,j]),energy_error=abs(1.-sample["R"]-sample["T"]),
                           rear_step_magnitude=abs(decay),rear_amplitude=abs(mt),
                           lattice_complex_error=max(abs(mr-r),abs(mt-t)),
                           lattice_field_error=float(np.max(abs(field-a["grid_field"][0]))),
                           continuum_complex_error=max(abs(mr-cr),abs(mt-ct)))
                products[kind,angle,nx] = mr,mt
            else:
                verify = [a[k] for k in ("r","t","grid_field","power_r","power_t")]
                row["all_masked"] = (product["field"] is None and "R" not in sample and
                    all(np.isnan(v.real).all() and (not np.iscomplexobj(v) or np.isnan(v.imag).all()) for v in verify))
        results.append(row)
    matched = [v for v in results if v["case"] in p["media_front_layer_rear"]]
    defined = [v for v in results if v["valid"]]
    angle_error = max(max(abs(np.asarray(products[k,-41,nx])-products[k,41,nx]))
                      for k in p["media_front_layer_rear"] for nx in p["meshes"])
    improvement = []
    for k in p["media_front_layer_rear"]:
        for a in p["angles_deg"]:
            seq = [v["continuum_complex_error"] for v in matched if (v["case"],v["angle_deg"]) == (k,a)]
            improvement.extend(first/second for first,second in zip(seq,seq[1:]))
    gates = {
        "classifications":all(v["valid"] == (v["expected_mask"] is None) for v in results),
        "all_masks":all(v["all_masked"] for v in results if not v["valid"]),
        "lattice_fields":max(max(v["lattice_field_error"],v["lattice_complex_error"]) for v in defined) <= 1e-9,
        "flux":max(v["energy_error"] for v in defined) <= 1e-10,
        "angle":angle_error<=1e-10,"continuum_limit":max(v["continuum_complex_error"] for v in matched if v["nx"]==128)<=.01,
        "continuum_refines":min(improvement)>=2,
        "TIR":all(v["T"]<=1e-9 and v["rear_amplitude"]>.1 and v["rear_step_magnitude"]<1 for v in matched if v["case"]=="TIR"),
        "tunnelling":all(.01<v["T"]<1 for v in matched if v["case"]=="tunnelling"),
    }
    out = {"protocol":str(PROTOCOL),"native_cases":len(cases),"raw_data":str(args.data),
           "results":results,"gates":gates,"maximum_angle_error":angle_error,
           "minimum_continuum_error_reduction":min(improvement),
           "native_CPU_s":sum(v["seconds"] for v in results),
           "archive_adversaries":mutate_test(args.data/"TIR-minus-32")}
    before = args.data/"before.json"
    if before.exists() and before.resolve() != args.output.resolve():
        out["before_fix_rejected"] = {k:v["rejected"] for k,v in json.loads(before.read_text())["archive_adversaries"].items()}
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False,default=lambda x:x.item())+"\n")
    print("native cases",len(cases),"physical gates",gates,"archive",
          {k:v["rejected"] for k,v in out["archive_adversaries"].items()})


if __name__ == "__main__":
    main()

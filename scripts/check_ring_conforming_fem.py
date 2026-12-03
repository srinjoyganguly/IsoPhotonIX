"""Independently solve the asymmetric physical ring-guide straight cross-section on a conforming mesh."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest

CASES = [(1,8,3,False),(1,14,3,False),(2,6,3,False),(2,10,3,False),(2,14,3,False),(2,14,4,True)]
WAVE = 1.5483870967741937


def name(case):
    order,height,span,flipped = case
    return f"order{order}-height{height}-span{span}-flip{int(flipped)}"


def solve(order, count, span, flipped):
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri
    from scripts.check_measured_corners_fem import grid_axis
    free = int(next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")).split()[1])
    if free < 6*1024**2:
        raise MemoryError("Conforming solve requires 6 GiB available memory.")
    width, height = .4, .18
    x = grid_axis(width, span, round(count*width/height))
    z = grid_axis(height, span, count)
    template = MeshTri.init_tensor(x, z)
    x0,z0 = template.p
    mesh = MeshTri(np.stack((-x0 if flipped else x0,z0)),template.t)
    basis = Basis(mesh, ElementTriP0(), intorder=6)
    xyz = mesh.p[:,mesh.t]
    xm,zm = xyz.mean(axis=1)
    silicon = (abs(xm)<width/2)&(abs(zm)<height/2)
    oxide = zm < -height/2
    if (silicon & oxide).any():
        raise ValueError("Material regions overlap.")
    a,b = xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0]
    areas = .5*abs(a[0]*b[1]-a[1]*b[0])
    actual = [float(areas[m].sum()) for m in (silicon, oxide, ~(silicon|oxide))]
    exact = [width*height,(span-height)*span/2,span**2-width*height-(span-height)*span/2]
    if not np.allclose(actual,exact,rtol=0,atol=1e-12):
        raise ValueError("Conforming mesh fails the physical material areas.")
    eps = np.where(silicon,3.48**2,np.where(oxide,1.44**2,1.))
    start = monotonic()
    modes = compute_modes(basis,eps,WAVE,order=order,num_modes=3,metallic_boundaries=True,n_guess=2.)
    observed = [dict(neff=float(m.n_eff.real),imag=float(m.n_eff.imag),te=float(m.te_fraction)) for m in modes]
    eligible = [m for m in observed if 1.44 < m["neff"] < 3.48 and abs(m["imag"])<=1e-8 and m["te"]>.75]
    return dict(order=order,over_height=count,span_um=span,flipped=flipped,actual_element_areas_um2=actual,
        expected_areas_um2=exact,elapsed_seconds=monotonic()-start,modes=observed,tracked=len(eligible)==1,
        tracked_neff=eligible[0]["neff"] if len(eligible)==1 else None,elements=int(mesh.nelements),
        dofs=int(modes[0].basis.N),peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def campaign(data):
    data.mkdir(parents=True,exist_ok=True)
    controls={}
    for order in (1,2):
        dest=data/f"pec-te10-order{order}.json"
        if not dest.is_file():
            subprocess.run([sys.executable,"-m","scripts.check_measured_corners_fem",str(data),"--order",str(order),"--pec-control"],check=True)
        controls[str(order)]=json.loads(dest.read_bytes())
    cases={}
    for c in CASES:
        dest=data/(name(c)+".json")
        if not dest.is_file():
            subprocess.run([sys.executable,"-m","scripts.check_ring_conforming_fem",str(data),"--case",str(CASES.index(c))],check=True)
        cases[name(c)] = json.loads(dest.read_bytes())
    if not all(r["tracked"] for r in cases.values()):
        return dict(cases=cases,analytic_controls=controls,qualified=False,failure="Ambiguous or unbound FEM mode.")
    high=[cases[name(c)]["tracked_neff"] for c in CASES[-3:]]
    first=cases[name(CASES[1])]["tracked_neff"]
    spread=max(high)-min(high);boundary=abs(high[-1]-high[-2]);order_gap=abs(first-high[-2])
    ok=bool(spread<=.0005 and boundary<=.0002 and order_gap<=.002 and
            max(r["absolute_error"] for r in controls.values())<=1e-4)
    folder=ROOT/"docs/verification"
    evidence=folder/"ring-vertical-registration.json"
    prior=json.loads(evidence.read_bytes())
    compare={}
    for mesh in (20,24):
        rows=prior["cases"][f"r{mesh}_crop1.45"]
        comparisons={}
        for observable in ("continuous","full"):
            zero=rows["zero"]["straight"][observable];half=rows["filed_registration"]["straight"][observable]
            advantage=[abs(zero-q)-abs(half-q) for q in high]
            ranking="unresolved"
            if ok and min(advantage)>=.001:ranking="half-cell closer"
            if ok and max(advantage)<=-.001:ranking="zero closer"
            comparisons[observable]=dict(zero_index=zero,half_index=half,
                half_cell_error_reduction_range=[min(advantage),max(advantage)],ranking=ranking)
        compare[str(mesh)]=comparisons
    return dict(protocol_sha256=digest(folder/"ring-independent-fem-protocol.json"),source_sha256=digest(Path(__file__)),
        geometry_builder_and_pec_test_sha256=digest(ROOT/"scripts/check_measured_corners_fem.py"),
        femwell_version=version("femwell"),skfem_version=version("scikit-fem"),wavelength_um=WAVE,
        native_operator_receipt_sha256=digest(evidence),silicon_width_um=.4,silicon_height_um=.18,
        refractive_indices=dict(si=3.48,oxide=1.44,upper_air=1.),analytic_controls=controls,cases=cases,
        qualified=ok,high_order_finite_range=[min(high),max(high)],high_order_spread=spread,
        wide_box_flipped_diagonal_difference=boundary,order1_vs_order2_finest_difference=order_gap,coarse_comparison=compare,
        scope="Independent full-vector, axially continuous, physical straight guide with interface-conforming triangles. This finite refinement bracket constrains local phase-index errors; it does not identify a resonant scattering site or replace the loaded-ring time-domain measurements.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--case",type=int,choices=range(len(CASES)));a=p.parse_args()
    if a.case is not None:
        c=CASES[a.case];dest=a.data/(name(c)+".json");result=solve(*c)
    else:
        if a.output is None:p.error("--output is required for a campaign")
        dest=a.output;result=campaign(a.data)
    with dest.open("x") as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write("\n")
    print(dest.name,flush=True)

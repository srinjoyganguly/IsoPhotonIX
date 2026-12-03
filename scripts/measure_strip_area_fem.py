"""Independent full-E-field area of the published strip on a conforming Maxwell mesh."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from femwell.maxwell.waveguide import compute_modes
from skfem import Basis, ElementTriP0, MeshTri

from scripts.check_measured_corners_fem import grid_axis


def areas(mode):
    et, longitudinal = mode.basis.interpolate(mode.E)
    transverse = np.sum(abs(et)**2, axis=0)
    intensity = transverse + abs(longitudinal)**2
    weights = mode.basis.dx
    def area(i):
        return float(np.sum(i*weights)**2 / np.sum(i**2*weights))
    full = area(intensity)
    factor = -1.5 + 2.25j
    scaled = np.sum(abs(factor*et)**2,axis=0) + abs(factor*longitudinal)**2
    if abs(area(scaled)/full-1) > 1e-12:
        raise ValueError("The field area depends on arbitrary complex normalization.")
    return dict(area_um2=full, transverse_only_area_um2=area(transverse),
                longitudinal_l2_fraction=float(np.sum(abs(longitudinal)**2*weights)/np.sum(intensity*weights)),
                neff=[float(mode.n_eff.real),float(mode.n_eff.imag)],
                quasi_te_fraction=float(mode.te_fraction))


def rectangle(count, span, flip, epsilon):
    width, height = 0.5, 0.22
    x = grid_axis(width, span, round(count*width/height))
    y = grid_axis(height, span, count)
    mesh = MeshTri.init_tensor(x,y)
    if flip:
        mesh = MeshTri(np.asarray([-mesh.p[0],mesh.p[1]]),mesh.t)
    basis = Basis(mesh, ElementTriP0(), intorder=8)
    centre = mesh.p[:,mesh.t].mean(axis=1)
    inside = (abs(centre[0])<width/2) & (abs(centre[1])<height/2)
    area = float(np.sum(basis.dx[inside]))
    if abs(area-width*height)>1e-12:
        raise ValueError("The discretized silicon does not match the physical cross section.")
    start=time.monotonic()
    modes = compute_modes(basis,np.where(inside,epsilon[0],epsilon[1]),1.55,num_modes=3,
                          order=2,metallic_boundaries=True,n_guess=3.45)
    rows = [areas(m) for m in modes if 1.46 < m.n_eff.real < 3.48]
    modes_by_pol = {}
    for name,test in (("quasi_TE",lambda r:r["quasi_te_fraction"]>.8),
                      ("quasi_TM",lambda r:r["quasi_te_fraction"]<.2)):
        candidates = [r for r in rows if test(r)]
        if not candidates:
            raise ValueError("Missing independently identified fundamental "+name)
        modes_by_pol[name] = max(candidates,key=lambda r:r["neff"][0])
    return dict(elements=mesh.nelements,cells_over_height=count,span_um=span,flipped=flip,
                silicon_area_um2=area,seconds=time.monotonic()-start,modes=modes_by_pol)


def pec():
    a,b,n,wavelength = 0.8,0.37,1.8,1.55
    mesh=MeshTri.init_tensor(np.linspace(-a/2,a/2,29),np.linspace(-b/2,b/2,19))
    basis=Basis(mesh,ElementTriP0(),intorder=8)
    exact_index=float(np.sqrt(n*n-(wavelength/(2*a))**2))
    mode=compute_modes(basis,np.full(basis.N,n*n),wavelength,order=2,
                       metallic_boundaries=True,n_guess=exact_index)[0]
    measurement=areas(mode)
    exact_area=2*a*b/3
    if abs(measurement["neff"][0]-exact_index)>1e-4 or abs(measurement["area_um2"]/exact_area-1)>.001:
        raise ValueError("Homogeneous rectangular-waveguide control failed.")
    return dict(expected_neff=exact_index,expected_area_um2=exact_area,measured=measurement)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    protocol_path=Path(__file__).resolve().parents[1]/"docs/verification/strip-area-independent-fem-protocol.json"
    protocol=json.loads(protocol_path.read_bytes())
    args.folder.mkdir(parents=True,exist_ok=True)
    epsilon=[complex(*protocol["waveguide"][key]) for key in ("core_epsilon","cladding_epsilon")]
    tests=[("pec",pec)]+[(f"cells{count}-span{span}-reverse{int(flip)}",
             lambda c=count,s=span,f=flip:rectangle(c,s,f,epsilon))
             for count,span,flip in [(8,3,False),(14,3,False),(22,3,False),(22,4,True)]]
    for name,call in tests:
        output=args.folder/(name+".json")
        if output.exists():
            continue
        row=call()
        row.update(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                   femwell=version("femwell"),scikit_fem=version("scikit-fem"))
        with output.open("x") as handle:
            json.dump(row,handle,indent=2,allow_nan=False)
            handle.write("\n")
        print(name,row.get("modes",row.get("measured")),flush=True)


if __name__=="__main__":
    main()

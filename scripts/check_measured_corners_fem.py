"""Independently solve published die means on meshes conforming to all four silicon edges."""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
from femwell.maxwell.waveguide import compute_modes
from skfem import Basis, ElementTriP0, MeshTri


def grid_axis(feature, span, count):
    inner = np.linspace(-feature / 2, feature / 2, count + 1)
    position = feature / 2
    step = feature / count
    exterior = []
    while position < span / 2:
        step = min(step * 1.24, 0.15)
        position = min(position + step, span / 2)
        exterior.append(position)
    return np.r_[-np.asarray(exterior)[::-1], inner, exterior]


def solve(base, height, count, span, flip, order, *, top=None, wavelength=1.55, core=3.48, cladding=1.44, guess=2.35, profile=None):
    if top is None:
        top = base - 2 * height / math.tan(math.radians(85))
    horizontal = grid_axis(base, span, round(count * base / height))
    vertical = grid_axis(height, span, count)
    if profile is None:
        levels=np.array([-height/2,height/2])
        left=-np.array([base,top])/2
        right=-left
    else:
        fraction,left,right=np.asarray(profile,float).T
        if (not np.all(np.isfinite([fraction,left,right])) or fraction[0]!=0 or fraction[-1]!=1
                or np.any(np.diff(fraction)<=0) or np.any(right<=left) or min(left)<=-span/2 or max(right)>=span/2
                or not np.isclose(right[0]-left[0],base,rtol=1e-8)):
            raise ValueError("Specify increasing physical profile levels from 0 to 1 with valid lateral bounds.")
        levels=(fraction-.5)*height
        vertical=np.unique(np.r_[vertical,levels])
    reference = MeshTri.init_tensor(horizontal, vertical)
    x, y = reference.p.copy()
    for level in vertical:
        row = y == level
        l, r = np.interp(level,levels,left), np.interp(level,levels,right)
        x[row] = np.interp(x[row], [-span / 2, -base / 2, base / 2, span / 2],
                           [-span / 2, l, r, span / 2])
    mesh = MeshTri(np.stack([-x if flip else x, y]), reference.t)
    basis = Basis(mesh, ElementTriP0(), intorder=6)
    triangles = mesh.p[:, mesh.t]
    cx, cy = triangles.mean(axis=1)
    physical_x=-cx if flip else cx
    inside = (np.abs(cy) < height / 2) & (physical_x > np.interp(cy,levels,left)) & (physical_x < np.interp(cy,levels,right))
    u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = float((0.5 * np.abs(u[0] * v[1] - u[1] * v[0]))[inside].sum())
    exact = float(np.sum(np.diff(levels)*((right-left)[:-1]+(right-left)[1:])/2))
    if not math.isclose(area, exact, abs_tol=1e-13, rel_tol=1e-12):
        raise ValueError("Mesh does not reproduce the specified silicon area.")
    epsilon = np.where(inside, core ** 2, cladding ** 2)
    start = monotonic()
    mode = compute_modes(basis, epsilon, wavelength, metallic_boundaries=True, n_guess=guess, order=order)[0]
    index = complex(mode.n_eff)
    if abs(index.imag) > 1e-8 or not cladding < index.real < core:
        raise ValueError("Expected a guided, lossless mode.")
    return dict(neff=index.real, elapsed_s=monotonic() - start, elements=int(mesh.nelements),
                vector_dofs=int(mode.basis.N), core_area_um2=area, analytic_area_um2=exact,
                span_um=span, cells_over_height=count, flipped_diagonal=flip, element_order=order, quasi_te_fraction=float(mode.te_fraction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 12, 18])
    parser.add_argument("--span", default=3.0, type=float)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--pec-control", action="store_true")
    args = parser.parse_args()
    if args.pec_control:
        a, b, index, wavelength = 1.2, 0.6, 2.5, 1.55
        mesh = MeshTri.init_tensor(np.linspace(0, a, 33), np.linspace(0, b, 17))
        basis = Basis(mesh, ElementTriP0(), intorder=6)
        exact = math.sqrt(index ** 2 - (wavelength / (2 * a)) ** 2)
        mode = compute_modes(basis, np.full(basis.N, index ** 2), wavelength,
                             order=args.order, metallic_boundaries=True, n_guess=exact)[0]
        actual = float(mode.n_eff.real)
        report = dict(analytic_neff=exact, measured_neff=actual, absolute_error=abs(actual-exact),
                      a_um=a, b_um=b, index=index, wavelength_um=wavelength, element_order=args.order)
        if abs(actual - exact) > 1e-4:
            raise ValueError(f"PEC waveguide failed: {report}")
        filename = args.directory / f"pec-te10-order{args.order}.json"
        with filename.open("x") as output:
            json.dump(report, output, allow_nan=False, indent=2)
        print(report, flush=True)
        return
    for count in args.cells:
        for die in ("center", "edge"):
            source = json.loads((args.directory / (die + "-extraction.json")).read_text())
            base = source["optically_extracted_mean_base_width_nm"] / 1000
            height = source["optically_extracted_mean_height_nm"] / 1000
            path = args.directory / f"{die}-fem-h{count}-s{args.span:g}-f{int(args.flip)}-o{args.order}.json"
            if path.exists():
                raise FileExistsError(path)
            receipt = solve(base, height, count, args.span, args.flip, args.order)
            receipt.update(die=die, femwell=version("femwell"), skfem=version("scikit-fem"),
                           bottom_width_um=base, height_um=height, wavelength_um=1.55)
            encoded = json.dumps(receipt, allow_nan=False, indent=2)
            with path.open("x") as output:
                output.write(encoded + "\n")
            print(die, count, receipt["neff"], receipt["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()

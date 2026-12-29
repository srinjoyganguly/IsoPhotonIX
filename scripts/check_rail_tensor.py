"""Sample inverse dielectric at the integer sites used by the native update."""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from scripts.measure_rail_refinement import PLAN, digest, experiment, rail

PROTOCOL = PLAN.with_name("circuit-rail-tensor-protocol.json")


def check(x, tensor, row, axis, mesh):
    width = .5 if axis == 1 else .25
    radius = mesh*width/2
    # x is the signed offset from the rail centre in cells.
    p = np.maximum(0., np.minimum(radius, x+.5)-np.maximum(-radius, x-.5))
    if p.sum() != mesh*width or not np.isfinite(tensor).all():
        raise ValueError("Incomplete material cut")
    a, b = 3.48**2, 1.45**2
    diag = tensor[:, row].real
    if row == axis:
        expected = p/a+(1-p)/b
        observed = (diag-1/b)/(1/a-1/b)
    else:
        expected = 1/(p*a+(1-p)*b)
        observed = (1/diag-b)/(a-b)
    error = abs(tensor-expected[:, None]*np.eye(3)[row])
    extent = float(observed.sum()/mesh-width)
    return dict(rows=len(x), max_error=float(error.max()), extent_error_um=extent,
                mismatches=np.argwhere(error > 1e-8).tolist(),
                passed=bool(error.max() <= 1e-8 and abs(extent) <= 1e-6))


def sample(mp, mesh, q, spec, k):
    cfg = rail.setup(rail.Case(mesh, "original", q, 1, k), spec)
    model = json.loads(rail.MODEL.read_bytes())
    center = mp.Vector3(*cfg["center_um"])
    a = model["straight_extent"]
    vertices = [center+mp.Vector3(x, y, -.125) for x, y in
                ((-a, -.25), (a, -.25), (a, .25), (-a, .25))]
    sim = mp.Simulation(dimensions=3, resolution=mesh, Courant=.5, cell_size=mp.Vector3(*cfg["cell_um"]),
                        k_point=mp.Vector3(k), ensure_periodicity=False,
                        geometry=[mp.Prism(vertices, height=.25, material=mp.Medium(index=3.48))],
                        boundary_layers=[mp.PML(.75, direction=d) for d in (mp.Y, mp.Z)],
                        default_material=mp.Medium(index=1.45), symmetries=[])
    try:
        sim.init_sim()
        grid = sim.fields.gv
        axes = (mp.X, mp.Y, mp.Z)
        for row, c in enumerate((mp.Ex, mp.Ey, mp.Ez)):
            corner = grid.little_owned_corner(c)
            for axis in (1, 2):
                origin = [0, 1.25*mesh, q]
                n = int(mesh*(.25 if axis == 1 else .125))+3
                sites, values = [], []
                for j in range(-n, n+1):
                    coords = [int(corner.in_direction(d)) for d in axes]
                    for i in (1, 2):
                        coords[i] += 2*round(origin[i]-coords[i]/2)
                    coords[axis] += 2*j
                    site = mp.ivec(*coords)
                    if not grid.owns(site):
                        raise ValueError("Unexpected unowned material site")
                    sites.append(coords)
                    values.append([sim.structure.get_chi1inv(c, d, site) for d in axes])
                tensor = np.array(values)
                x = np.array(sites)[:, axis]/2-origin[axis]
                yield row, axis, sites, tensor, check(x, tensor, row, axis, mesh)
    finally:
        sim.reset_meep()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec, parent, _ = experiment()
    import meep as mp
    if (digest(PLAN) != json.loads(PROTOCOL.read_bytes())["refinement_sha256"]
            or mp.__version__ != "1.35.0" or mp.count_processors() != 1
            or len(os.sched_getaffinity(0)) != 1):
        raise ValueError("Unexpected plan, CPU affinity or solver")
    mp.verbosity(0)
    cuts = {}
    for m in (32, 36, 40, 44, 48):
        for q in spec["offsets_cells"]:
            for row, axis, sites, values, metrics in sample(mp, m, q, spec, parent["fixed"]["k_cycles_per_um"][1]):
                cuts[f"{m}/{q}/E{'xyz'[row]}/{'xyz'[axis]}"] = dict(
                    **metrics, sites_half_cells=sites, real=values.real.tolist(), imag=values.imag.tolist())
    study = dict(protocol_sha256=digest(PROTOCOL), solver="Meep "+mp.__version__, target="CPU",
                 worker_sha256=digest(Path(__file__)), cuts=cuts)
    data = json.dumps(study, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with args.output.open("xb") as handle:
        handle.write(gzip.compress((data+"\n").encode(), mtime=0))
    print("Cuts", len(cuts), "failed", sum(not v["passed"] for v in cuts.values()))


if __name__ == "__main__":
    main()

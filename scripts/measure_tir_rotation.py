"""Complete the planar Ez orientation matrix with CPU Meep and restart per case."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import meep as mp
import numpy as np

from scripts.measure_evanescent_meep import BETA, HIGH, PERIOD, PLANES, PROTOCOL, WAVE, sha

DOC = PROTOCOL.parent
PLAN = DOC/"tir-rotation-protocol.json"
POSES = ("x++", "x+-", "x-+", "x--", "y+-", "y--")
KINDS = ("reference", "TIR", "tunnelling")


def dielectric(kind, depth):
    air = {"reference": np.zeros_like(depth, dtype=bool),
           "TIR": depth > .115, "tunnelling": abs(depth) < .115}
    return np.where(air[kind], 1., HIGH**2)


def bulk(sim, kind, axis, sign, m, position):
    grid = sim.fields.gv
    site = grid.little_owned_corner(mp.Ez)
    site.set_direction(1-axis, 0)
    lo = site.in_direction(axis)
    hi = grid.big_owned_corner(mp.Ez).in_direction(axis)
    nodes = np.arange(lo, hi+1, 2)
    centers = -4+(np.arange(8*m)+.5)/m

    def keep(z):
        return abs(abs(z)-.115) > 1.25/m

    nodes = nodes[keep(nodes/(2*m))]
    values = []
    for i in nodes:
        site.set_direction(axis, int(i))
        if not grid.owns(site):
            raise ValueError("Unowned update sample.")
        values.append(sim.structure.get_chi1inv(mp.Ez, mp.Z, site))
    centers = centers[keep(centers)]
    epsilon = np.array([sim.get_epsilon_point(position(d, 0)) for d in centers])
    return dict(owned=sign*nodes/(2*m), inverse=np.array(values), centers=sign*centers, epsilon=epsilon)


def errors(kind, a):
    expected = dielectric(kind, a["centers"])
    predicted = expected.copy()
    predicted[0] = 3/(1+2/expected[0])
    return [float(max(abs(x))) for x in (a["inverse"]-1/dielectric(kind, a["owned"]),
                                         a["epsilon"]-expected, a["epsilon"]-predicted)]


def capture(root, pose, m, kind):
    folder = root/pose/f"{kind}-{m}"
    folder.mkdir(parents=True, exist_ok=True)
    path, raw = folder/"metadata.json", folder/"arrays.npz"
    identity = dict(case=kind, pose=pose, resolution=m, meep=mp.__version__, solver="Meep CPU",
                    protocol_sha256=sha(PROTOCOL), plan=sha(PLAN), acquisition=sha(Path(__file__)),
                    base=sha(Path(__file__).with_name("measure_evanescent_meep.py")))
    if path.exists():
        old = json.loads(path.read_bytes())
        if any(old[k] != v for k, v in identity.items()) or old["sha256"] != sha(raw):
            raise ValueError("Checkpoint mismatch.")
        return old
    if raw.exists():
        raise FileExistsError(raw)
    axis = "xy".index(pose[0])
    sign, bloch = (1 if ch == "+" else -1 for ch in pose[1:])
    h = mp.Hy if axis == mp.X else mp.Hx
    factor = -sign if axis == mp.X else sign

    def position(n, t):
        return mp.Vector3(n,t) if axis == mp.X else mp.Vector3(t,n)

    geometry = []
    if kind != "reference":
        length, center = (5-.115, sign*(5+.115)/2) if kind == "TIR" else (.23, 0)
        extent = position(length, mp.inf)
        extent.z = mp.inf
        geometry = [mp.Block(size=extent, center=position(center, 0),
                             material=mp.Medium(index=1.))]
    size = position(0, PERIOD)
    source = mp.Source(mp.GaussianSource(1/WAVE, fwidth=.2/WAVE, cutoff=4), component=mp.Ez,
                       center=position(-sign*2.35, 0), size=size,
                       amp_func=lambda p: np.exp(1j*bloch*BETA*p[1-axis]))
    sim = mp.Simulation(cell_size=position(8, PERIOD), dimensions=2, resolution=m,
                        boundary_layers=[mp.PML(.8, direction=axis)], geometry=geometry,
                        k_point=position(0, bloch*BETA/(2*np.pi)), ensure_periodicity=False,
                        default_material=mp.Medium(index=HIGH), sources=[source],
                        Courant=.5, force_complex_fields=True)
    for face in (mp.Low, mp.High):
        sim.set_boundary(face, axis, mp.Metallic)
    monitors, flux = [], []
    for d in PLANES:
        p = position(sign*d, 0)
        monitors.append(sim.add_dft_fields([mp.Ez,h], 1/WAVE, 0, 1, center=p, size=size, yee_grid=False))
        flux.append(sim.add_flux(1/WAVE, 0, 1, mp.FluxRegion(center=p, size=size, direction=axis)))
    start = time.monotonic()
    sim.init_sim()
    data = bulk(sim, kind, axis, sign, m, position)
    steps = []
    for w in (0,1):
        if w == 0:
            sim.run(until_after_sources=45)
        else:
            sim.run(until=40)
        steps.append([int(sim.fields.t), sim.meep_time(), time.monotonic()-start])
        for j, plane in enumerate(monitors):
            coords = sim.get_array_metadata(dft_cell=plane)
            fields = (bloch*coords[1-axis], sign*coords[axis], coords[3],
                      sim.get_dft_array(plane, mp.Ez, 0), factor*sim.get_dft_array(plane, h, 0))
            for k, val in zip("xywEH", fields, strict=True):
                data[f"window{w}_plane{j}_{k}"] = np.asarray(val).ravel()
        data[f"window{w}_flux"] = sign*np.array([mp.get_fluxes(f)[0] for f in flux])
    if not all(v.size and np.isfinite(v).all() for v in data.values()):
        raise ValueError("Missing oriented fields.")
    with raw.open("xb") as out:
        np.savez_compressed(out, **data)
    err = errors(kind, data)
    identity.update(sha256=sha(raw), cpu_wall_s=steps[-1][-1], windows=steps, actual_dt_um_c=sim.fields.dt,
                    maximum_bulk_epsilon_error=err[1], errors=err, peak_KiB=resource.getrusage(0).ru_maxrss)
    sim.reset_meep()
    with path.open("x") as out:
        json.dump(identity, out, allow_nan=False)
    print(pose, m, kind, steps[-1], err, flush=True)
    return identity


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("lane", type=int, choices=(0,1))
    args = p.parse_args()
    if mp.__version__ != "1.35.0" or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Use pinned one-core Meep.")
    mp.verbosity(0)
    for name in POSES[args.lane::2]:
        for res in (40,80):
            for case in KINDS:
                capture(args.out, name, res, case)

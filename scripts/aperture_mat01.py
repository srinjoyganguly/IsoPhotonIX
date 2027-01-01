"""Acquire simultaneous transverse fields and native flux in matched Meep runs."""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from scripts import flux_si30 as f

PLAN = f.PLAN.with_name("aperture-mat01-protocol.json")
PIN = "1f4e0270d7f4a6ea950b17a90ec02935308c7fe96c7aee29a7b34dc06995c284"
X = (1.75, 2.)
Y = -1.875
RING = ("isolated", "loaded")
GUIDE = ("g64", "g61", "g67")


def identity():
    base = f.preflight()
    if f.sha(PLAN) != PIN or base["worker"] != json.loads(PLAN.read_bytes())["worker"]:
        raise ValueError("Changed plan or worker")
    return dict(base, sampler=f.sha(__file__), registration=PIN, numpy=np.__version__)


def reference(r, case):
    s = RING.index(case)
    pinned = json.loads(PLAN.read_bytes())["traces"][2*(r == 32)+s]
    path = PLAN.parents[2]/f"datasets/si30/flux/r{r}-{case}/samples.npy"
    if f.sha(path) != pinned:
        raise ValueError("Changed historical flux")
    return np.load(path, allow_pickle=False)


def build(r, case):
    if case in RING:
        return f.build(r, case == "loaded")
    import meep as mp
    v = mp.Vector3
    src = mp.EigenModeSource(src=mp.GaussianSource(int(case[1:])/100, fwidth=.1, cutoff=4),
                             center=v(-1.25, Y), size=v(0, 1.25, 1.5), direction=mp.X,
                             eig_band=1, eig_match_freq=True, eig_parity=mp.EVEN_Z,
                             eig_resolution=2*r, eig_tolerance=1e-12)
    guide = mp.Block(center=v(0, Y), size=v(mp.inf, .5, .25), material=mp.Medium(index=3.48))
    sim = mp.Simulation(cell_size=v(5.5, 6.5, 3), resolution=r, default_material=mp.Medium(index=1.44),
                        geometry=[guide], boundary_layers=[mp.PML(.75)], Courant=.5,
                        symmetries=[mp.Mirror(mp.Z)], sources=[src])
    sim.init_sim()
    if sim.fields.dt != .5/r or sim.fields.last_source_time() != 80:
        raise ValueError("Wrong calibration clock")
    return sim


def plane(x):
    import meep as mp
    return dict(center=mp.Vector3(x, Y), size=mp.Vector3(0, 1.25, 1.5))


def grid(sim):
    data = []
    for x in X:
        q, y, z, w = sim.get_array_metadata(**plane(x))
        np.testing.assert_allclose(q, [x], atol=1e-13, rtol=0)
        if w.shape != (len(y), len(z)) or not np.all(w >= 0) or abs(w.sum()-1.875) > 1e-12:
            raise ValueError("Invalid integration area")
        data.append((y, z, w))
    for a, b in zip(*data):
        np.testing.assert_array_equal(a, b)
    return data[0]


def sample(sim, ring):
    import meep as mp
    row = f.row(sim) if ring else [sim.meep_time()]
    fields = []
    sim.fields.synchronize_magnetic_fields()
    try:
        for x in X:
            p = plane(x)
            row.append(sim.flux_in_box(mp.X, **p))
            fields.append([sim.get_array(component=c, **p) for c in (mp.Ey, mp.Ez, mp.Hy, mp.Hz)])
    finally:
        sim.fields.restore_magnetic_fields()
    if ring and not row[11] == row[12] == row[-1]:
        raise ArithmeticError("Broken aperture symmetry")
    return row, np.asarray(fields)


def save(path, **data):
    with path.open("xb") as stream:
        np.savez(stream, **data)
    return f.sha(path)


def pilot(case, folder, key):
    folder.mkdir()
    s = build(8, case)
    grid(s)
    for _ in range(640):
        s.fields.step()
    split = folder/"split"
    f.checkpoint(split, s, key, [])

    def collect(sim):
        rows = []
        for i in range(32):
            sim.fields.step()
            if i % 2:
                v, a = sample(sim, case in RING)
                rows.append(np.r_[v, a.ravel()])
        return np.array(rows)

    first = collect(s)
    s.reset_meep()
    second = build(8, case)
    f.restore(split, second, key)
    again = collect(second)
    h = save(folder/"pilot.npz", uninterrupted=first, resumed=again)
    if not np.isfinite(first).all() or not np.any(first):
        raise ValueError("Invalid pilot")
    np.testing.assert_array_equal(first, again)
    f.write(folder/"pilot.json", dict(key, sha=h))


def verify_pilots(root, stamp):
    for case in ("loaded", "g64"):
        path = root/f"r8-{case}"
        key = dict(stamp, resolution=8, case=case, sha=f.sha(path/"pilot.npz"))
        if json.loads((path/"pilot.json").read_bytes()) != key:
            raise ValueError("Require matching pilot")
        with np.load(path/"pilot.npz") as raw:
            np.testing.assert_array_equal(raw["uninterrupted"], raw["resumed"])


def acquire(root, r, case, resume):
    t0 = time.monotonic()
    stamp = identity()
    key = dict(stamp, resolution=r, case=case)
    folder = root/f"r{r}-{case}"
    if r == 8:
        if case not in ("loaded", "g64") or resume:
            raise ValueError("Use r8 for new restart tests only")
        return pilot(case, folder, key)
    verify_pilots(root, stamp)
    folder.mkdir(exist_ok=bool(resume))
    if (folder/"run.json").exists():
        raise FileExistsError("Complete acquisition")
    ring = case in RING
    previous = reference(r, case) if ring else None
    sim = build(r, case)
    y, z, w = grid(sim)
    steps = int((320.25 if ring else 120)*2*r)
    if resume:
        if resume.resolve().parent != folder.resolve():
            raise ValueError("Wrong case")
        state = json.loads((resume/"state.json").read_bytes())
        parts = state["parts"]
        if any(f.sha(folder/k) != h for k, h in parts.items()):
            raise ValueError("Incomplete checkpoint")
        rows = f.restore(resume, sim, dict(key, parts=parts))
        count = sum(len(np.load(folder/k, mmap_mode="r")) for k in parts)
        if count != len(rows):
            raise ValueError("Interrupted stream")
    else:
        parts, rows = {}, []
    start = sim.timestep()
    fields = []
    for i in range(start+int(bool(resume)), steps+1):
        if i:
            sim.fields.step()
        if i % (r//4) == 0 and (not ring or i >= 320*r):
            row, a = sample(sim, ring)
            if a.shape != (2, 4, len(y), len(z)) or not np.isfinite(a).all() or not np.isfinite(row).all():
                raise ArithmeticError("Invalid field data")
            if ring:
                np.testing.assert_array_equal(row[:13], previous[len(rows)])
            rows.append(row)
            fields.append(a)
        if i and (i % (80*r) == 0 or i == steps):
            label = f"{i}-{time.time_ns()}"
            if fields:
                path = folder/(label+".npy")
                with path.open("xb") as stream:
                    np.save(stream, np.array(fields))
                parts[path.name] = f.sha(path)
                fields.clear()
            if i < steps:
                f.checkpoint(folder/label, sim, dict(key, parts=parts), rows)
    a = np.asarray(rows)
    np.testing.assert_array_equal(a[:, 0], np.arange(1283 if ring else 961)/8)
    if ring and a[:, :13].tobytes() != previous.tobytes():
        raise ArithmeticError("Historical monitor mismatch")
    if sim.timestep() != steps:
        raise RuntimeError("Native clock mismatch")
    result = folder/"data.npz"
    key.update(steps=steps, dt=sim.fields.dt, parts=parts, cpu=sorted(os.sched_getaffinity(0)),
               data=save(result, rows=a, y=y, z=z, w=w), start=start,
               resume=f.sha(resume/"state.json") if resume else None,
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               elapsed_s=time.monotonic()-t0)
    f.write(folder/"run.json", key)
    print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("r", type=int, choices=(8, 24, 32))
    parser.add_argument("case", choices=RING+GUIDE)
    parser.add_argument("--resume", type=Path)
    acquire(**vars(parser.parse_args()))

"""Acquire the isolated rail matrix on Meep CPU, restarting at completed k points."""
import argparse
import json
import os
from pathlib import Path
import resource
import time
from typing import NamedTuple

import numpy as np

from scripts.measure_circuit_bloch import digest

PROTOCOL = Path("docs/verification/circuit-rail-offset-protocol.json")
MODEL = Path("examples/hierarchical-coupler/lead-model.json")
PARENT = Path("docs/verification/circuit-bloch-cell-protocol.json")


class Case(NamedTuple):
    mesh: int
    domain: str
    offset: float
    periods: int
    k: float

    @property
    def uniform(self):
        return self.domain == "uniform"

    @property
    def name(self):
        return (f"{self.domain}-r{self.mesh}-q{int(self.offset*4)}"
                f"-x{self.periods}-k{self.k:.3f}")

    def cell(self, spec):
        yz = [2/self.mesh]*2 if self.uniform else spec["transverse_um"][self.domain]
        return [self.periods/self.mesh, *yz]


def registered():
    spec = json.loads(PROTOCOL.read_bytes())
    for name, expected in spec["inputs_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed control {name}")
    parent = json.loads(PARENT.read_bytes())
    ks = parent["fixed"]["k_cycles_per_um"]
    cases = [Case(m, "uniform", 0, p, ks[1])
             for m in spec["meshes_per_um"] for p in (1, 2)]
    cases += [Case(m, d, q, 1, k)
              for m in spec["meshes_per_um"] for d in spec["transverse_um"]
              for q in spec["offsets_cells"] for k in ks]
    return spec, parent, cases


def setup(case, spec):
    model = json.loads(MODEL.read_bytes())
    y = 0. if case.uniform else next(p["y"] for p in model["ports"] if p["name"] == "left_upper")
    z = case.offset / case.mesh
    offsets = [0., .25/case.mesh] if case.uniform else [0., .125, -.125, .75, -.75]
    return dict(case=case._asdict(), cell_um=case.cell(spec), center_um=[0., y, z],
                probe_dy_um=offsets, mirror=False, protocol_sha256=digest(PROTOCOL),
                worker_sha256=digest(Path(__file__)),
                frequency_per_um=case.k/model["core_index"] if case.uniform else 1/1.55)


def acquire(mp, case, spec, folder):
    started = time.monotonic()
    cfg = setup(case, spec)
    model = json.loads(MODEL.read_bytes())
    core = mp.Medium(index=model["core_index"])
    center = mp.Vector3(*cfg["center_um"])
    size = mp.Vector3(*cfg["cell_um"])
    if case.uniform:
        geometry, layers, background = [], [], core
        launch_size = mp.Vector3(0, size.y, size.z)
    else:
        a, b, h = model["straight_extent"], model["width"]/2, model["height"]
        vertices = [center+mp.Vector3(x, y, -h/2)
                    for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]
        geometry = [mp.Prism(vertices, height=h, material=core)]
        layers = [mp.PML(model["pml_um"], direction=d) for d in (mp.Y, mp.Z)]
        background = mp.Medium(index=model["cladding_index"])
        launch_size = mp.Vector3()
    pulse = mp.GaussianSource(cfg["frequency_per_um"], fwidth=.085, cutoff=4)
    sim = mp.Simulation(dimensions=3, resolution=case.mesh, Courant=.5, cell_size=size,
                        k_point=mp.Vector3(case.k), ensure_periodicity=False,
                        geometry=geometry, boundary_layers=layers, symmetries=[],
                        default_material=background,
                        sources=[mp.Source(pulse, component=mp.Ey, center=center, size=launch_size)])
    points = [center+mp.Vector3(0, offset, 0) for offset in cfg["probe_dy_um"]]
    times, values = [], []

    def sample(s):
        if s.meep_time() >= 110:
            times.append(s.meep_time())
            values.append([s.get_field_point(mp.Ey, pt) for pt in points])

    try:
        sim.run(mp.at_every(.25, sample), until=196.)
        fields = {}
        if not case.uniform:
            for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                fields[name] = np.asarray(sim.get_array(center=center, size=mp.Vector3(0, 1.5, 1.),
                                                        component=getattr(mp, name), cmplx=True))
        raw = folder/"traces.npz"
        with raw.open("xb") as f:
            np.savez_compressed(f, time_um_c=times, signed_Ey=values, **fields)
        record = dict(**cfg, raw_sha256=digest(raw), solver="Meep "+mp.__version__,
                      numpy=np.__version__, target="CPU", affinity=sorted(os.sched_getaffinity(0)),
                      dt_um_c=float(sim.fields.dt), steps=int(sim.timestep()), samples=len(times),
                      wall_seconds=time.monotonic()-started,
                      worker_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with (folder/"stage.json").open("x") as f:
            json.dump(record, f, allow_nan=False, indent=2)
        print(case.name, record["wall_seconds"], record["worker_peak_KiB"], flush=True)
    finally:
        sim.reset_meep()


def checked(folder, case, spec):
    record = json.loads((folder/"stage.json").read_bytes())
    if (any(record.get(k) != v for k, v in setup(case, spec).items())
            or record["raw_sha256"] != digest(folder/"traces.npz")
            or record["solver"] != "Meep 1.35.0" or record["target"] != "CPU"
            or len(record["affinity"]) != 1 or record["dt_um_c"] != .5/case.mesh
            or record["steps"] != 392*case.mesh):
        raise ValueError(f"Stage identity or clock mismatch at {case.name}")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--lane", type=int, choices=(0, 1), required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    import meep as mp
    if mp.__version__ != "1.35.0" or mp.count_processors() != 1:
        raise RuntimeError("Expected serial Meep 1.35.0")
    mp.verbosity(0)
    spec, _, cases = registered()
    args.root.mkdir(exist_ok=True, parents=True)
    for case in cases[args.lane::2]:
        folder = args.root/case.name
        if args.resume and folder.exists():
            checked(folder, case, spec)
            continue
        folder.mkdir()
        print("Starting", case.name, flush=True)
        acquire(mp, case, spec, folder)
        checked(folder, case, spec)


if __name__ == "__main__":
    main()

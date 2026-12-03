"""Acquire independent native, bilateral, 3D Meep fields for the registered finite strip step."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np


PROTOCOL = Path("docs/verification/vector-eme-meep-step-protocol.json")
PLAN = json.loads(PROTOCOL.read_bytes())
PLANES = PLAN["ports_x_um"]
FREQ = 1 / PLAN["wavelength_um"]
CORE = PLAN["epsilon_core"]
CLAD = PLAN["epsilon_cladding"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_name(mesh, span, polarization, widths):
    return f"r{mesh}-w{span}-{polarization}-" + "-".join(str(round(w * 1000)) for w in widths)


def connected_strip(left, right):
    if left == right:
        return mp.Block(center=mp.Vector3(), size=mp.Vector3(mp.inf, left, .22), material=mp.Medium(epsilon=CORE))
    vertices = [(-4, -left/2), (0, -left/2), (0, -right/2), (4, -right/2),
                (4, right/2), (0, right/2), (0, left/2), (-4, left/2)]
    return mp.Prism(vertices=[mp.Vector3(x, y, -.11) for x, y in vertices], height=.22,
                    material=mp.Medium(epsilon=CORE))


def acquire(root, mesh, span, polarization, widths):
    key = stage_name(mesh, span, polarization, widths)
    path = root / key
    path.mkdir(parents=True, exist_ok=True)
    record = path / "receipt.json"
    raw = path / "fields.npz"
    config = dict(mesh=mesh, span_um=span, polarization=polarization, widths_um=list(widths),
                  meep=mp.__version__, numpy=np.__version__, python=platform.python_version(),
                  source_sha256=digest(Path(__file__)), protocol_sha256=digest(PROTOCOL))
    reference = None
    if widths[0] != widths[1]:
        ref = root / stage_name(mesh, span, polarization, (widths[0], widths[0]))
        certified = json.loads((ref / "receipt.json").read_bytes())
        if certified["archive_sha256"] != digest(ref / "fields.npz"):
            raise ValueError("Matched straight reference archive identity changed.")
        with np.load(ref / "fields.npz", allow_pickle=False) as data:
            reference = (data["incident_flux_E"], data["incident_flux_H"])
        config["matched_reference_sha256"] = certified["archive_sha256"]
    if record.exists():
        saved = json.loads(record.read_bytes())
        if saved["configuration"] != config or digest(raw) != saved["archive_sha256"]:
            raise ValueError("Saved acquisition identity changed. Preserve the old stage and choose a fresh directory.")
        return
    if raw.exists():
        raise ValueError("Uncertified stage exists. Preserve it before retrying.")
    te = polarization == "TE"
    parity = (mp.ODD_Y + mp.EVEN_Z) if te else (mp.EVEN_Y + mp.ODD_Z)
    size = mp.Vector3(0, span, span)
    source = mp.EigenModeSource(src=mp.GaussianSource(FREQ, fwidth=.22, cutoff=3.5),
                                center=mp.Vector3(-1.875, 0, 0), size=size, direction=mp.X,
                                eig_band=1, eig_parity=parity, eig_match_freq=True)
    sim = mp.Simulation(cell_size=mp.Vector3(6., span, span), resolution=mesh, Courant=.5,
                        k_point=mp.Vector3(), default_material=mp.Medium(epsilon=CLAD),
                        geometry=[connected_strip(*widths)], eps_averaging=True, sources=[source],
                        symmetries=[mp.Mirror(mp.Y, phase=-1 if te else 1), mp.Mirror(mp.Z, phase=1 if te else -1)],
                        boundary_layers=[mp.PML(.625, direction=mp.X)])
    components = [mp.Ey, mp.Ez, mp.Hy, mp.Hz]
    fields = [sim.add_dft_fields(components, [FREQ], center=mp.Vector3(x), size=size, yee_grid=False)
              for x in PLANES]
    outer = [sim.add_flux(FREQ, 0, 1, mp.FluxRegion(center=mp.Vector3(x), size=size, direction=mp.X))
             for x in (PLANES[0], PLANES[-1])]
    def coefficients(flux):
        data = sim.get_eigenmode_coefficients(flux, [1], eig_parity=parity, eig_tolerance=1e-10)
        return data.alpha[0, 0], data.kpoints[0].x
    snapshots, native, incident_e, incident_h, scatter, positions = [], [], [], [], [], []
    elapsed, times = [], []
    started = perf_counter()
    try:
        for check in range(2):
            if check == 0:
                sim.run(until_after_sources=35)
            else:
                sim.run(until=30)
            elapsed.append(perf_counter() - started)
            times.append(sim.meep_time())
            snapshots.append([[np.asarray(sim.get_dft_array(field, c, 0)).squeeze() for c in components] for field in fields])
            results = [coefficients(flux) for flux in outer]
            native.append([r[0] for r in results])
            positions.append([r[1] for r in results])
            actual = sim.get_flux_data(outer[0])
            incident_e.append(actual.E.copy())
            incident_h.append(actual.H.copy())
            if reference is not None:
                # Restore the original accumulator before extending the late-time window.
                difference = type(actual)(actual.E - reference[0][check], actual.H - reference[1][check])
                sim.load_flux_data(outer[0], difference)
                scatter.append(coefficients(outer[0])[0])
                sim.load_flux_data(outer[0], actual)
        coords = [sim.get_array_metadata(dft_cell=p) for p in fields]
        y, z, quadrature = coords[0][1:]
        if not all(np.allclose(v[1], y) and np.allclose(v[2], z) and np.allclose(v[3], quadrature) for v in coords):
            raise ValueError("Physical transverse coordinate quadrature differs between planes.")
        samples = {name: float(np.real(sim.get_epsilon_point(mp.Vector3(*p)))) for name, p in
                   {"core_L": (-1, 0, 0), "core_R": (1, 0, 0), "below": (1, 0, -.75),
                    "above": (1, 0, .75), "beside": (1, .75, 0)}.items()}
        if any(abs(v-(CORE if name.startswith("core") else CLAD)) > 1e-7 for name, v in samples.items()):
            raise ValueError("Actual sampled bulk material differs from the registered symmetric optical stack.")
        np.savez_compressed(raw, fields=np.asarray(snapshots), native_alpha=native,
                            native_scattered_alpha=np.asarray(scatter), mpb_k_cycles_per_um=positions,
                            incident_flux_E=incident_e, incident_flux_H=incident_h, y=y, z=z, weights=quadrature,
                            times_um_c=times, port_x_um=PLANES)
        receipt = dict(configuration=config, archive_sha256=digest(raw), epsilon_probe=samples, mesh_cells=[round(6*mesh), round(span*mesh), round(span*mesh)],
                       cpu_affinity=sorted(os.sched_getaffinity(0)), cpu_wall_s=perf_counter()-started, elapsed_at_dft_s=elapsed,
                       actual_time_um_c=times, actual_steps=int(sim.timestep()), area_um2=float(np.sum(quadrature)),
                       field_shape=list(np.shape(snapshots)), actual_backend="Meep native CPU")
        record.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(key, round(receipt["cpu_wall_s"], 2), "s", flush=True)
    finally:
        sim.reset_meep()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--mesh", type=int, required=True, choices=(24, 32))
    parser.add_argument("--span", type=float, choices=(3., 4.5), default=3.)
    parser.add_argument("--polarization", nargs="+", choices=("TE", "TM"), default=["TE", "TM"])
    parser.add_argument("--only-reference", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    mp.verbosity(0)
    for pol in args.polarization:
        pairs = [(.5, .5), (.46, .46)] if args.only_reference else [(.5, .5), (.46, .46), (.5, .46), (.46, .5)]
        for widths in pairs:
            acquire(args.raw, args.mesh, args.span, pol, widths)

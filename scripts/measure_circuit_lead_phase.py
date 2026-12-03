"""Measure the phase of travelling electric and magnetic fields on a straight circuit lead."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.calibrate_multiport import build_simulation, project, run_until_settled


def acquire(model_path, root, mesh, launch_name):
    import meep as mp

    mp.verbosity(0)
    payload = model_path.read_bytes()
    model = json.loads(payload)
    if model["case"] != "coupler-network-2":
        raise ValueError("The registered experiment requires the two-coupler mask.")
    launch = next(i for i, row in enumerate(model["ports"]) if row["name"] == launch_name)
    port = model["ports"][launch]
    y = port["y"]
    direction = port["inward_sign"]
    root.mkdir(parents=True, exist_ok=True)
    stem = root / f"r{mesh}-{launch_name}"
    record = stem.with_suffix(".json")
    archive = stem.with_suffix(".npz")
    if record.exists() or archive.exists():
        raise FileExistsError(f"Retain the prior acquisition at {stem}.")
    started = time.monotonic()
    sim, monitors = build_simulation(mp, model, launch, mesh, True)
    locations = np.array([-6., 0., 6.])
    flux = [
        sim.add_flux(1 / 1.55, .04, 3, mp.FluxRegion(
            center=mp.Vector3(x, y), size=mp.Vector3(0, *model["aperture"]), direction=mp.X
        ), decimation_factor=1) for x in locations
    ]
    line = sim.add_dft_fields([mp.Ey, mp.Hz], 1 / 1.55, .04, 3,
                              center=mp.Vector3(0, y, 0), size=mp.Vector3(16, 0, 0),
                              decimation_factor=1)

    def observed():
        electric, magnetic = [np.stack([np.asarray(sim.get_dft_array(line, comp, i)).reshape(-1)
                                        for i in range(3)]) for comp in (mp.Ey, mp.Hz)]
        forward, backward, indices = [], [], []
        for location, monitor in zip(locations, flux, strict=True):
            plane = {**port, "x": float(location)}
            plus, neff, _, _ = project(mp, sim, monitor, plane, model, direction, mesh)
            minus, _, _, _ = project(mp, sim, monitor, plane, model, -direction, mesh)
            forward.append(plus)
            backward.append(minus)
            indices.append(neff * direction)
        return {"Ey": electric, "Hz": magnetic, "forward": np.array(forward),
                "backward": np.array(backward), "port_index": np.array(indices)}

    try:
        settled = run_until_settled(mp, sim, monitors, model, 240., 48.)
        first = observed()
        sim.run(until=16.)
        late = observed()
        x, actual_y, actual_z, weights = map(np.asarray, sim.get_array_metadata(dft_cell=line))
        if (not np.all(np.isfinite(x)) or not np.all(np.diff(x) > 0)
                or not np.isclose(actual_y, y).all() or not np.isclose(actual_z, 0.).all()
                or first["Ey"].shape != (3, len(x))):
            raise ValueError("The line differs from the registered signed-field coordinate system.")
        frequency = np.asarray(mp.get_flux_freqs(flux[0]))
        arrays = {"x_um": x, "y_um": actual_y, "z_um": actual_z, "weights": weights,
                  "port_x_um": locations, "frequency_per_um": frequency,
                  **first, **{"late_" + key: value for key, value in late.items()}}
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("A native Maxwell measurement is non-finite.")
        draft = archive.with_suffix(".pending.npz")
        np.savez_compressed(draft, **arrays)
        draft.replace(archive)
        info = dict(solver="Meep " + mp.__version__, device="CPU", mesh=mesh, launch=launch_name,
                    direction=direction, model_sha256=hashlib.sha256(payload).hexdigest(),
                    array_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), stage=settled,
                    total_steps=int(sim.timestep()), wall_seconds=time.monotonic()-started)
        record.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    finally:
        sim.reset_meep()
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mesh", type=int, choices=(16, 20, 28))
    parser.add_argument("launch", choices=("left_upper", "right_upper"))
    options = parser.parse_args()
    acquire(options.model, options.output, options.mesh, options.launch)

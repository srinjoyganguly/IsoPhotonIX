"""Project complete archived Meep DFT fields at the original physical circuit port planes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def project_column(folder, name):
    import meep as mp
    from meep.simulation import FluxData
    from scripts.calibrate_multiport import as_pairs, build_simulation, project

    mp.verbosity(0)
    config = json.loads((folder / "config.json").read_bytes())
    summary = json.loads((folder / "report.json").read_bytes())
    model = config["model"]
    ports = model["ports"]
    launch = [p["name"] for p in ports].index(name)
    raw = folder / (name + "-monitors.npz")
    if summary["version"] != mp.__version__ or summary["native_monitor_sha256"][raw.name] != file_sha(raw):
        raise ValueError("Native propagation archive does not match its acquisition.")
    columns = []
    with np.load(raw, allow_pickle=False) as fields:
        for reference in (True, False):
            sim, monitors = build_simulation(mp, model, launch, config["resolution"], reference)
            try:
                for i, monitor in monitors.items():
                    prefix = "reference" if reference else f"port{i+1}"
                    sim.load_flux_data(monitor, FluxData(E=fields[prefix+"_E"], H=fields[prefix+"_H"]))
                    orientation = ports[i]["inward_sign"] * (1 if reference else -1)
                    amp, _, _, _ = project(mp, sim, monitor, ports[i], model, orientation, config["resolution"])
                    if reference:
                        incident = amp
                    else:
                        columns.append(amp / incident)
            finally:
                sim.reset_meep()
    return dict(launch=name, s=as_pairs(np.asarray(columns).T), arrays_sha256=file_sha(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--launch", nargs="+")
    args = parser.parse_args()
    report = json.loads((args.folder / "report.json").read_bytes())
    rows = [project_column(args.folder, name) for name in (args.launch or report["input_ports"])]
    with args.output.open("x") as handle:
        json.dump(dict(wavelength_um=report["wavelength_um"], columns=rows), handle, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

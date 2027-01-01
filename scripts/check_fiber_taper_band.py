"""Compare the independent smooth Ansys taper differential with full-device port phase at five frequencies."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from scripts.qualify_fiber_apertures import ROOT, sha
from scripts.qualify_fiber_smooth_taper import local_index, model, study

EVIDENCE = ROOT / "docs/verification"


def compare(paths, cache):
    proof = EVIDENCE / "finite-fiber-ansys-refinement.json"
    verified = json.loads(proof.read_bytes())
    locked = EVIDENCE / "finite-fiber-smooth-taper.json"
    monochrome = json.loads(locked.read_bytes())
    native = {}
    for path in paths:
        report = json.loads(required_report_bytes(path))
        case = next(c for c in verified["cases"] if c["arrays_sha256"] == report["arrays_sha256"])
        archive = path.parent / report.get("arrays_file", "arrays.npz")
        if not archive.is_file():
            archive = cache / (report["arrays_sha256"] + ".npz")
        if sha(archive) != report["arrays_sha256"]:
            raise ValueError("The native full-vector port fields differ from their measured acquisition.")
        with np.load(archive) as values:
            np.testing.assert_array_equal(values["dev_wavelength_um"], case["wavelength_um"])
            native[case["mesh"]] = values["dev_mode_neff"].real.copy()
    pair, = verified["mesh_pairs"]
    if pair["meshes"] != [20, 22] or set(native) != {20, 22}:
        raise ValueError("Use the registered, measured 20/22 pair.")
    rows = []
    for i, wavelength in enumerate(pair["wavelength_um"]):
        estimates = {}
        terminals = {}
        for mesh in (20, 22):
            m = model(mesh)
            estimates[mesh] = [study(mesh, count, wavelength=wavelength)["phase_to_wide_rad"][0] for count in (33, 65)]
            approximated = local_index(m, mesh, m["output_x"], m["guide_width"], wavelength=wavelength)[0]
            terminals[mesh] = float(approximated - native[mesh][i])
        coarse, fine = np.array(estimates[22]) - estimates[20]
        if wavelength == 1.55:
            np.testing.assert_allclose(fine, monochrome["mesh_phase_rad"][0], atol=1e-10, rtol=0)
        measured = pair["S11_S21_phase_delta_rad"][i][1]
        eligible = (measured is not None and abs(coarse - fine) <= .01
                    and all(abs(delta) <= .08 for delta in terminals.values()))
        residual = float(np.angle(np.exp(1j * (measured - fine)))) if eligible else None
        rows.append(dict(wavelength_um=wavelength, terminal_signed_index_errors=terminals,
                         quadrature_change_rad=float(fine - coarse), smooth_mesh_phase_rad=float(fine),
                         full_port_phase_rad=measured, qualified_comparison=eligible,
                         full_minus_smooth_phase_rad=residual, within_point_one=None if residual is None else abs(residual) <= .1))
    return dict(protocol_sha256=sha(EVIDENCE / "finite-fiber-smooth-taper-band-protocol.json"),
                fine_pair_source_sha256=sha(proof), monochrome_source_sha256=sha(locked), rows=rows,
                scope="Secondary phase-budget diagnostic. The full port includes propagation, launch, tooth scattering "
                      "and the remaining guide. The exported native complex S parameters are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs=2, type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "datasets/calibration-arrays")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    record = compare(args.receipts, args.cache)
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")

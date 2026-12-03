"""Bind independent receiver, beam, resource and material checks to the same native grating."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.qualify_fiber_apertures import sha


def load(path):
    return json.loads(path.read_bytes())


def centroid(case):
    wavelength_nm = 1000 * np.array(case["wavelength_um"])
    power = np.array(case["native_S11_S21_power"])[:, 1]
    if not all(case["valid_bins"]) or np.trapezoid(power, wavelength_nm) <= 0:
        return None
    return float(np.trapezoid(power * wavelength_nm, wavelength_nm) / np.trapezoid(power, wavelength_nm))


def assemble(args):
    result = load(args.comparison)
    original = load(args.native)
    source = original["arrays_sha256"]
    if not original["passed"] or original["actual_device"] != "cuda:0":
        raise ValueError("The native Maxwell run did not complete on the selected GPU.")
    matches = [c for c in result["cases"] if c["arrays_sha256"] == source]
    if len(matches) != 1:
        raise ValueError("Expected exactly one scored native acquisition.")
    tested = matches[0]
    for name, path in (("sdk_receiver", args.receiver), ("sdk_illumination", args.beam)):
        document = load(path)
        row, = [r for r in document["examples"] if r["arrays_sha256"] == source]
        if row["mesh"] != tested["mesh"]:
            raise ValueError("The independent SDK and Maxwell meshes differ.")
        if name == "sdk_receiver":
            np.testing.assert_allclose(row["native_power"], np.array(tested["native_S11_S21_power"])[:, 1],
                                       rtol=1e-5, atol=1e-8)
        result[name] = document
    observed = load(args.framebuffer)
    if observed["resolution"] != tested["mesh"] or observed["geometry"] != tested["geometry"]:
        raise ValueError("The GPU telemetry is for a different geometry.")
    if set(observed["stages"]) != {"reference", "device"}:
        raise ValueError("Both physical stages require observations.")
    result.update(native_arrays_sha256=source, holdout_protocol_sha256=sha(args.protocol), framebuffer=observed)
    result["native_geometry_timing"] = {}
    for role in ("reference", "device"):
        stage = original["stages"][role]
        perf = stage["performance"]
        if perf["cuda_event_elapsed_seconds"] <= 0 or perf["platform"] not in ("gpu", "cuda"):
            raise ValueError("Require native CUDA timing and explicit device placement.")
        actual_shape = list(perf["grid_shape"])
        cells = int(np.prod(actual_shape))
        if cells != perf["cells"] or len(actual_shape) != 3:
            raise ValueError("Inconsistent native 3D grid dimensions.")
        elapsed = perf["cuda_event_elapsed_seconds"]
        steps = perf["steps"]
        spacing = 1 / original["settings"]["resolution"]
        result["native_geometry_timing"][role] = dict(
            device=perf["device_kind"], grid_shape=actual_shape, represented_full_shape=stage["full_shape"],
            spacing_nm=1000 * spacing, pml_cells=stage["pml_cells"], pml_um=stage["pml_cells"] * spacing,
            cells=cells, steps=steps, cell_steps=cells * steps, dt_seconds=perf["dt_seconds"],
            simulated_time_fs=perf["simulated_time_fs"], elapsed_cuda_seconds=elapsed,
            elapsed_million_cell_steps_per_second=cells * steps / elapsed / 1e6,
            compile_seconds=perf["compile_seconds"], synchronized_step_seconds=perf["synchronized_step_seconds"],
            kernel_active_seconds=perf.get("kernel_active_seconds"), sample_z_um=stage["sample_plane_z_um"],
            raw_output_coordinate_um=stage["output_plane_x_um"],
            collocated_output_x_um=stage["output_plane_x_um"] - spacing / 2,
            sampled_vertical_extent_um=stage["sampled_vertical_um"],
        )
    if args.prediction:
        forecast = load(args.prediction)
        if forecast["protocol_sha256"] != result["holdout_protocol_sha256"]:
            raise ValueError("The prediction and measurement use different registrations.")
        lower, higher = sorted(result["cases"], key=lambda c: c["mesh"])
        if higher != tested or lower["material"] != higher["material"]:
            raise ValueError("The spectral holdout requires a physical mesh pair.")
        v0, v1 = centroid(lower), centroid(higher)
        delta = v1 - v0 if v0 is not None and v1 is not None else None
        forecast_nm = forecast["predicted_shift_nm"]
        result["centroid_screen"] = dict(
            prediction_sha256=sha(args.prediction), meshes=[lower["mesh"], higher["mesh"]],
            band_nm=[1500, 1600], finite_band_centroids_nm=[v0, v1], finite_band_delta_nm=delta,
            independent_slab_delta_nm=forecast_nm,
            signs_agree=bool(np.sign(delta) == np.sign(forecast_nm)) if delta is not None else None,
            scope="Five sampled guide powers with trapezoidal wavelength weights. This finite-band centroid "
                  "does not locate a continuous spectral maximum or measure a slab eigenvalue.",
        )
    if args.intervention:
        intervention = load(args.intervention)
        if (intervention["control_arrays_sha256"] != source or not intervention["port_planes_exact"]
                or not all(intervention["exact_arrays"].values())):
            raise ValueError("The intervention and fixed-source controls differ.")
        result["fixed_source"] = intervention
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "native", "receiver", "beam", "framebuffer", "protocol", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prediction", type=Path)
    group.add_argument("--intervention", type=Path)
    args = parser.parse_args()
    result = assemble(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

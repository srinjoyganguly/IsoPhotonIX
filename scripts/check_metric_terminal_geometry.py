"""Independently check physical source, chip, and monitor invariants of the shifted grating lead."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import settings
from scripts.finite_grating_metric_grid import mesh, permittivity_planes
from scripts.measure_finite_metric import indices, sha
from scripts.metric_observation_plane import center_observation
from scripts.metric_terminal_control import PROTOCOL, physical_grid


def compare(nm=40, extension="lead-6um"):
    model = settings("tidy3d", 12)
    x, y, z0 = mesh(nm)
    z, _ = center_observation(z0)
    new = physical_grid(x, model["pml"], extension)
    orig_pml, _ = indices(x, x[0] + model["pml"], x[-1] - model["pml"])
    added = len(new) - len(x)
    interface = orig_pml + added
    np.testing.assert_array_equal(x[orig_pml:], new[interface:])
    np.testing.assert_allclose(x[:orig_pml+1] - x[0], new[:orig_pml+1] - new[0], rtol=0, atol=1e-13)
    if extension == "lead-6um":
        np.testing.assert_allclose(new[0] - x[0], -6.0, rtol=0, atol=1e-13)
    ys = y[(len(y)-1)//2:]
    compared = 0
    for component in range(3):
        old_slices = permittivity_planes((x, ys, z), component)
        new_slices = permittivity_planes((new, ys, z), component)
        for old_slice, new_slice in zip(old_slices, new_slices, strict=True):
            np.testing.assert_array_equal(old_slice[orig_pml:], new_slice[interface:])
            # Even before the chip, each new material slice must extend the same uniform strip.
            if added:
                np.testing.assert_array_equal(new_slice[orig_pml:interface],
                     np.broadcast_to(old_slice[orig_pml], new_slice[orig_pml:interface].shape))
            compared += old_slice[orig_pml:].size
    return {
        "mesh_nm": nm, "extension_um": float(x[0] - new[0]), "added_x_cells": added,
        "native_half_shapes": [[len(a)-1, len(ys)-1, len(z)-1] for a in (x,new)],
        "original_interior_start_um": float(x[orig_pml]), "shifted_interior_start_um": float(new[orig_pml]),
        "aperture_guide_x_um": -model["taper"] - model["buffer"]/2,
        "x_port_and_original_interior_nodes_bitwise_equal": True,
        "all_common_inverse_epsilon_values_bitwise_equal": int(compared),
        "extension_cross_section_bitwise_identical_to_straight_strip": True,
        "original_translated_PML_cell_max_abs_difference_um": float(np.max(abs(np.diff(new[:orig_pml+1])-np.diff(x[:orig_pml+1])))),
        "protocol_sha256": sha(PROTOCOL),
    }


def native_constructions(original_receipt):
    import gc
    from scripts.measure_finite_metric import make, array_sha
    data = {}
    common = ("source_eh_sha256","source_delay_sha256","dt_seconds","upper_z_colocated_um",
              "output_x_lower_edge_um","source_z_lower_edge_um","pml")
    for study in ("duration","lead-6um"):
        target,cfg,key,objects,arrays,meta,coords = make("tidy3d",40,"device","cpu","plan",terminal=study)
        data[study] = {k:meta[k] for k in (*common,"half_y_shape","epsilon_sha256","protocol_sha256",
                                         "terminal_implementation_sha256")}
        data[study]["aperture_coordinates_sha256"]={k:array_sha(coords[k]) for k in
             ("upper_x_edges_um","upper_y_edges_um","port_y_edges_um","port_z_edges_um")}
        del target,cfg,key,objects,arrays,meta,coords
        gc.collect()
    for k in (*common,"aperture_coordinates_sha256"):
        if data["duration"][k]!=data["lead-6um"][k]:
            raise ValueError("Native physical registration differs: "+k)
    original=json.loads(original_receipt.read_bytes())
    if original["requested_target"]!="gpu" or original["geometry"]!="tidy3d" or original["local_tooth_nm"]!=40:
        raise ValueError("Expected the independent original forty-nanometre GPU device")
    if original["raw_sha256"]!=sha(original_receipt.with_suffix(".npz")):
        raise ValueError("Original native grating archive differs")
    # The source offsets are compared between CPU constructions. Floating-point sampling on
    # CPU and CUDA may differ in their last bit, so their source delays are not equated here.
    for k in ("source_eh_sha256","dt_seconds","upper_z_colocated_um","output_x_lower_edge_um",
              "source_z_lower_edge_um","half_y_shape","pml","epsilon_sha256"):
        if original[k]!=data["duration"][k]:
            raise ValueError("Original registered GPU geometry differs: "+k)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--original-native", type=Path, help="Also construct both full CPU domains and check the measured original GPU receipt")
    a = p.parse_args()
    row = compare()
    if a.original_native:
        row["actual_native_CPU_constructions"] = native_constructions(a.original_native)
        row["original_nominal_GPU_equal_geometry_inputs"] = True
    a.output.write_text(json.dumps(row, indent=2) + "\n")

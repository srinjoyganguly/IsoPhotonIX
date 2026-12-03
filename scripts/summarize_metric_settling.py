"""Summarize the compact reference/device duration control from signed native fields."""
import argparse
import json
from pathlib import Path

from scripts.measure_finite_metric import array_sha
from scripts.qualify_finite_metric import as_complex, native_pair, sdk_basis, spectral


def summarize(directory):
    pair = native_pair(directory, "compact", 40, "cpu", "settling", "mirror-y")
    basis, index = sdk_basis(pair["device"][1])
    spectra = spectral(pair, basis)
    stages = {}
    for role, (meta, _) in pair.items():
        stages[role] = {key: meta[key] for key in (
            "native_index_windows", "window_fs", "source_ends_fs", "source_eh_sha256", "source_delay_sha256",
            "raw_sha256", "worker_sha256", "grid_implementation_sha256", "duration_implementation_sha256",
            "upper_z_colocated_um", "output_x_lower_edge_um", "dt_seconds", "duration")}
        perf = meta["performance"]
        stages[role].update({key: perf[key] for key in (
            "platform", "cells", "grid_shape", "steps", "synchronized_step_seconds", "compile_seconds")})
    if not all(row["duration"]["qualified"] for row in stages.values()):
        raise ValueError("A physical compact settling gate failed.")
    if stages["device"]["duration"]["normalization_reference_sha256"] != stages["reference"]["raw_sha256"]:
        raise ValueError("The receiver used a different incident acquisition.")
    return dict(scope="Eight-tooth, finite-width 3D compact control. Maxwell reference and device on CPU. This design differs from both twenty-tooth and curved vendor gratings.",
                wavelength_um=pair["device"][1]["wavelength_um"].tolist(), stages=stages,
                receiver_index=index.tolist(), receiver_basis_sha256=array_sha(basis),
                guide_power=spectra["power"][-1].tolist(), s11=as_complex(spectra["s11"][-1]),
                s21=as_complex(spectra["s21"][-1]), source="A distinct reference in air with the identical Gaussian source and native phase delays.",
                energy="FDTDX EnergyDetector integrates colocated electromagnetic energy with physical cell volumes in the non-PML region. Peak of the last 60 fs divided by peak since launch, sampled about every 4 fs.",
                termination="The last two post-pulse energy ratios must be below 1e-4. Two signed observation changes must pass the source and receiver gates. Elapsed time includes native propagation only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = summarize(args.data)
    with args.output.open("x") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")

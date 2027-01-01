"""Open the locked coarse-mesh smooth-taper predictions against the two original 3D field archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from scripts.qualify_fiber_apertures import ROOT, sha
from scripts.qualify_fiber_taper_fields import check_limits, native, pair

EVIDENCE = ROOT / "docs/verification"
PROTOCOL = EVIDENCE / "finite-fiber-smooth-taper-holdout-protocol.json"
PREDICTION = EVIDENCE / "finite-fiber-smooth-taper-holdout-prediction.json"


def check(cache):
    protocol = json.loads(PROTOCOL.read_bytes())
    prediction = json.loads(PREDICTION.read_bytes())
    if prediction["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("The frozen prediction and experimental registration differ.")
    paths = []
    terminal = {}
    for item in protocol["inputs"]:
        path = EVIDENCE / item["path"]
        body = required_report_bytes(path)
        if hashlib.sha256(body).hexdigest() != item["sha256"]:
            raise ValueError("Held-out receipt differs from its registered source.")
        paths.append(path)
        record = json.loads(body)
        m = record["settings"]
        if m.get("grating_domain") != "mirror-y" or m.get("grating_material_model") != "direct-yee":
            raise ValueError("Expected the same mirrored device and direct-cell model.")
        mesh = str(m["resolution"])
        raw = cache / (record["arrays_sha256"] + ".npz")
        if sha(raw) != record["arrays_sha256"]:
            raise ValueError("The full-vector terminal archive differs from its registered source.")
        with np.load(raw) as data:
            wave = np.flatnonzero(data["dev_wavelength_um"] == prediction["wavelength_um"]).item()
            n = float(data["dev_mode_neff"][wave].real)
        delta = prediction["terminal_index"][mesh] - n
        terminal[mesh] = dict(native_index=n, signed_error=delta, qualified=abs(delta) <= 0.08)
    check_limits()
    left, right = (native(p, cache) for p in paths)
    result = pair(left, right)
    np.testing.assert_allclose(result["sampled_x_um"], prediction["physical_x_um"], rtol=0, atol=1e-12)
    fine = np.array(prediction["differential_rad"]["65"])
    quadrature = float(np.max(abs(fine - prediction["differential_rad"]["33"])))
    residual = [float(np.angle(np.exp(1j * (a - b)))) if b is not None else None
                for a, b in zip(fine, result["relative_to_wide_end_rad"], strict=True)]
    passed = [None if value is None else abs(value) <= 0.10 for value in residual]
    return dict(protocol_sha256=sha(PROTOCOL), prediction_sha256=sha(PREDICTION), native=result,
                predicted_phase_wrapped_rad=np.angle(np.exp(1j * fine)).tolist(), residual_rad=residual,
                terminal=terminal, quadrature_change_rad=quadrature,
                gates=dict(terminal=all(row["qualified"] for row in terminal.values()),
                           quadrature=quadrature <= 0.01, phase_by_plane=passed,
                           whole_taper=all(v is True for v in passed)),
                scope="Predictions were frozen before the held-out field comparison. Wrapped phase is relative "
                      "to the same fixed physical wide-end plane. Unqualified positions have no signed residual.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "datasets/calibration-arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = check(args.cache)
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")

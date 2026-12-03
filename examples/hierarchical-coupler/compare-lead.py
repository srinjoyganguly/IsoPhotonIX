"""Compare the newly measured travelling fields with the reference at the selected mesh and launch."""
import json
import sys
from pathlib import Path

import numpy as np
from scripts.qualify_circuit_lead_phase import check_stage

base = Path(__file__).resolve().parent
target, mesh, launch = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
reference = json.loads((base / "reference.json").read_bytes())
expected = next(s for s in reference["stages"] if s["mesh"] == mesh and s["launch"] == launch)
fem = [c["independent_FEM_index"] for c in expected["channels"]]
actual = check_stage(target.parent, mesh, launch, fem)
assert actual["settled"] and actual["model_sha256"] == expected["model_sha256"]
keys = ("wavelength_um", "late_Ey_index", "max_backward_to_forward", "measured_minus_port")
errors = {}
for measured, recorded in zip(actual["channels"], expected["channels"], strict=True):
    assert measured["local_field_gate"] and measured["signed_port_gate"]
    for key in keys:
        np.testing.assert_allclose(measured[key],recorded[key],atol=1e-7,rtol=1e-6)
        errors[key] = max(errors.get(key, 0.), abs(measured[key]-recorded[key]))
    for field in ("Ey","Hz"):
        for measured_fit, recorded_fit in zip(measured[field],recorded[field],strict=True):
            np.testing.assert_allclose(list(measured_fit.values()),list(recorded_fit.values()),atol=1e-7,rtol=1e-6)
    for measured_pair, recorded_pair in zip(measured["port_pairs"], recorded["port_pairs"], strict=True):
        np.testing.assert_allclose(list(measured_pair.values()),list(recorded_pair.values()),atol=1e-7,rtol=1e-6)
summary = dict(mesh=mesh,launch=launch,expected_array_sha256=expected["raw_sha256"],
               measured_array_sha256=actual["raw_sha256"],identical_archive=actual["raw_sha256"]==expected["raw_sha256"],
               steps=actual["total_steps"],seconds=actual["wall_seconds"],maximum_observable_difference=errors)
(target.parent / (target.name+"-comparison.json")).write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))

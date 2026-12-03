"""Check the predicted straight phase shift against both independent native translated references."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.loaded_ring_x_spectra import MODE_WAVELENGTH,native,straight,WAVES


def run(original,translated,mesh=24):
    v=ROOT/"docs/verification/ring-vertical-registration.json";prediction=json.loads(v.read_bytes())
    slopes=[row["straight"] for row in prediction["summary"][str(mesh)]["signed_delta_n"].values()]
    index=int(np.flatnonzero(WAVES==MODE_WAVELENGTH)[0])
    result={}
    for role in ("bottom-reference","top-reference"):
        inputs=[native(d,mesh,role) for d in (original,translated)]
        prev,nxt=[straight(v) for v in inputs]
        if inputs[0]["receipt"]["native_port_planes_x_um"]!=inputs[1]["receipt"]["native_port_planes_x_um"]:
            raise ValueError("Straight before/after planes differ.")
        shift=(nxt["beta"][:,index]-prev["beta"][:,index])*MODE_WAVELENGTH/(2*np.pi)
        phase=shift*(2*np.pi/MODE_WAVELENGTH)*nxt["length_um"]
        valid=bool(prev["valid"][index] and nxt["valid"][index])
        err=max(abs(float(actual)-pred) for actual in shift for pred in slopes)
        result[role]=dict(matched_x_um=inputs[0]["receipt"]["native_port_planes_x_um"][:2],length_um=nxt["length_um"],
            native_field_identifiers=[r["receipt"]["native"]["performance"]["acquisition_id"] for r in inputs],
            stored_arrays_sha256=[r["receipt"]["arrays_sha256"] for r in inputs],
            delta_neff_at_80_90_100_percent=shift.tolist(),measured_phase_change_rad=phase.tolist(),
            predicted_delta_neff=slopes,maximum_index_residual=err,reference_valid=valid,
            qualified_under_existing_yee_threshold=bool(valid and err<=.0015))
    return dict(mesh=mesh,source_sha256=digest(Path(__file__)),prediction_sha256=digest(v),
       original_protocol_sha256=digest(ROOT/"docs/verification/ring-yee-phase-protocol.json"),
       wavelength_um=MODE_WAVELENGTH,references=result,scope="Actual FDTDX reference-port phase before and after translating the entire guide stack. This checks the straight numerical operator independently of full-ring phase.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("translated",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--mesh",type=int,choices=(20,24),default=24)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.original,a.translated,a.mesh),indent=2,allow_nan=False)+"\n")

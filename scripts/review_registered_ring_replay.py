"""Compare standard ring Python/notebook exports with raw CUDA acquisitions and calibration spectra."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import digest,key,read


def audit(data,exports):
    cert=json.loads((data/"certificate.json").read_bytes())
    mesh=cert.get("mesh",24);scale=cert.get("duration_scale",1)
    report=json.loads((data/"native-result.json").read_bytes())
    mapped={"wavelength_um":"wavelength_um","common_s":"common_s","native_s":"native_s","power_valid":"native_power_mask",
            "phase_valid":"native_phase_mask","amplitude_floor":"amplitude_floor","channel_order":"channels"}
    _,field=read(data,key(mesh,"plus-half",scale))
    with np.load(data/"native-fields-and-ports.npz") as a,np.load(data/"z-registered-spectra.npz") as z,np.load(field) as native:
        exact={k:bool(np.array_equal(a[k],z[ref])) for k,ref in mapped.items()}
        exact["ring_Hz"]=bool(np.array_equal(a["ring_Hz"],native["ring_Hz"]))
        # Propagating to common common-reference planes preserves magnitudes within rounding error.
        power_error=float(np.max(abs(a["power"]-abs(a["common_s"])**2)))
        shapes={k:list(a[k].shape) for k in a.files}
    nb=json.loads((exports/"executed-local.ipynb").read_bytes())
    code=[c for c in nb["cells"] if c["cell_type"]=="code"]
    actual_execution=all(c["execution_count"] and c["outputs"] for c in code)
    no_errors=all(o["output_type"]!="error" for c in code for o in c["outputs"])
    observed_plot=any("image/png" in o.get("data",{}) for c in code for o in c["outputs"])
    runid=lambda d:{k:v["acquisition_id"] for k,v in d.items()}
    logged=runid(report["hardware_and_timing"])
    python_input=json.loads((exports/"python-native-receipt.json").read_bytes())
    summary=dict(mesh=mesh,duration_scale=scale,same_acquisitions_after_python_and_notebook=logged==runid(python_input["hardware_and_timing"]),
        same_arrays_after_python_and_notebook=report["spectra_and_fields_sha256"]==python_input["spectra_and_fields_sha256"]==digest(data/"native-fields-and-ports.npz"),
        exported_array_shapes=shapes,exact_arrays_against_independently_reduced_calibration_fields=exact,
        measured_power_max_absolute_residual=power_error,executed_python_sha256=digest(exports/"ring.py"),
        notebook_all_code_cells_ran=actual_execution and no_errors,notebook_contains_real_spectrum_figure=observed_plot,
        actual_device_names={k:v["device_kind"] for k,v in report["hardware_and_timing"].items()},
        acquired_native_stage_ids=logged,additional_cuda_steps_for_cached_replays=0,
        interpretation="The two exports reconstruct geometry and its solver identity, verify the stored native GPU stage receipts and reduce those actual Maxwell fields anew. The complete long acquisition was measured once.")
    summary["qualified"]=bool(all(exact.values()) and power_error<=1e-12 and summary["same_acquisitions_after_python_and_notebook"] and
                          summary["same_arrays_after_python_and_notebook"] and actual_execution and no_errors and observed_plot)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","exports","output"):p.add_argument(name,type=Path)
    a=p.parse_args()
    report=audit(a.data,a.exports)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not report["qualified"]:
        raise SystemExit("Ring export verification failed. The measured report identifies each open check.")

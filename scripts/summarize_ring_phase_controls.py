"""Publish spectra and measured GPU cost while keeping full native field arrays local."""
import argparse
import json
from pathlib import Path

from scripts.loaded_ring_x_registration import digest


def compact(data):
    result_path=data/"control-result.json"
    report=json.loads(result_path.read_bytes())
    fields=["wavelength_um","phase_rad","reflected_reference_power","reflected_device_power","through_reference_power",
            "through_device_power","signed_offguide_reference","signed_offguide_device"]
    values=["reflection_amplitude_change","abs_excess_offguide","sum_abs_facewise_offguide","box_balance"]
    out=dict(qualified=report["qualified"],evaluation_sha256=report["evaluation_sha256"],
             protocol_sha256=report["protocol_sha256"],geometry_sha256=report["geometry_sha256"],
             complete_local_gate_receipt_sha256=digest(result_path),families={})
    for family,group in report["families"].items():
        metrics=values+(["tangent_field_residual","tangent_flux_residual"] if family=="bend" else ["total_offguide"])
        timing=group["timing"]
        rows=group["wavelengths"]
        out["families"][family]=dict(qualified=group["qualified"],timing=timing,columns=fields+metrics,
            spectra=[[r[f] for f in fields]+[r["limits_observed"][f] for f in metrics] for r in rows],
            failed_checks_by_wavelength={str(r["wavelength_um"]):[k for k,v in r["checks"].items() if not v] for r in rows})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(compact(a.data),separators=(",",":"),allow_nan=False)+"\n")

"""Integrity-checked compact public ring spectra and actual native device times."""
import hashlib
import json
from pathlib import Path

CATALOG_SHA256 = "9f950574fc00826d6fe7c94b2dd11d536da918f4abdfb392842fc11f11b5b3b8"

def measured_ring_catalog(root):
    payload=(Path(root)/"docs/verification/ring-workbench-measurements.json").read_bytes()
    if hashlib.sha256(payload).hexdigest()!=CATALOG_SHA256:
        raise ValueError("The installed ring measurement catalog differs from its verified receipt.")
    result=json.loads(payload)
    if result["schema"]!=1 or not result["rows"]:
        raise ValueError("The installed measurement catalog has an unsupported format.")
    return result


SPECTRA_SHA256 = "671c00b1ec27db426e2741166aed7d8e5db02a403d59c23d63d147f427dc9a86"


def measured_ring_spectrum(root, port, observable):
    """Read the signed common-plane spectrum. Each null is an original masked bin."""
    import gzip
    import math

    catalog = measured_ring_catalog(root)
    if port not in catalog["channel_order"] or observable not in ("power", "phase"):
        raise ValueError("Select a measured ring port and either power or phase.")
    payload = (Path(root)/"docs/verification/ring-plotted-spectra.json.gz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SPECTRA_SHA256:
        raise ValueError("The installed ring spectrum differs from its measured data.")
    samples = json.loads(gzip.decompress(payload))
    wavelength = samples["wavelength_nm"]
    if samples["schema"] != 1 or len(wavelength) != 1003:
        raise ValueError("Invalid ring spectral axis.")
    rows = []
    for record in catalog["rows"]:
        key = record["id"]
        origin = samples["runs"][key]
        if origin["receipt_sha256"] != record["source_sha256"] or origin["steps"] != record["clock"]["steps"]:
            raise ValueError("The curve and the measured run have different provenance.")
        values = origin["samples"][observable][port]
        if len(values) != len(wavelength) or any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError("Invalid accepted ring field values.")
        rows.append(dict(id=key, label=record["label"], steps=origin["steps"], simulated_time_fs=origin["simulated_time_fs"],
                         accepted=sum(x is not None for x in values), values=values))
    return dict(port=port,observable=observable,wavelength_nm=wavelength,runs=rows)

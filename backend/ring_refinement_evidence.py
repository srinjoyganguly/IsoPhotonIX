"""Integrity-checked compact public ring spectra and actual native device times."""
import hashlib
import json
from pathlib import Path

CATALOG_SHA256 = "ff25f3f3569e864156216d5584269c8a290a94735bc794ffec49a5ccb7e1d6ad"

def measured_ring_catalog(root):
    payload=(Path(root)/"docs/verification/ring-workbench-measurements.json").read_bytes()
    if hashlib.sha256(payload).hexdigest()!=CATALOG_SHA256:
        raise ValueError("The installed ring measurement catalog differs from its verified receipt.")
    result=json.loads(payload)
    if result["schema"]!=1 or not result["rows"]:
        raise ValueError("The installed measurement catalog has an unsupported format.")
    return result

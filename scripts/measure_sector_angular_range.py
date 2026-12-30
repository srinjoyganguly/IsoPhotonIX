"""Sample a registered physical cladding light cone with the full native mirror-reduced operator."""
import argparse
import json
from math import sqrt
from pathlib import Path

from backend.vector_eme_evidence import original_measurement_bytes
from hashlib import sha256
from scripts.measure_complete_radiation_pool import digest
from scripts.measure_sector_radiation import PREVIOUS,acquire,reduce_window

PROTOCOL=Path("docs/verification/vector-eme-wide-angle-protocol.json")
CENTERED=Path("docs/verification/vector-eme-mirror-sector.json")
FRACTIONS=(.45,.65,.80,.90,.96)
CACHE="mirror-wide-angle"


def shifts(raw,span):
    cfg=json.loads((raw/"recovered"/f"w{span}-p0.75"/"config.json").read_bytes())
    n=cfg["background_index"]
    return tuple(n*(1-sqrt(1-q*q)) for q in FRACTIONS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("acquire","reduce"));p.add_argument("raw",type=Path)
    p.add_argument("--window",type=float,choices=(6.,7.5));p.add_argument("--output",type=Path);a=p.parse_args()
    if a.operation=="acquire":
        if a.window is None:p.error("Select a registered physical window.")
        acquire(a.raw,a.window,protocol=PROTOCOL,folder_name=CACHE,offsets=shifts(a.raw,a.window))
        return
    if a.output is None:p.error("Select the compact public result file.")
    parent_bytes=original_measurement_bytes(CENTERED)
    anchor_bytes=original_measurement_bytes(PREVIOUS)
    parent=json.loads(parent_bytes);anchor=json.loads(anchor_bytes)
    if parent["previous_pool_sha256"]!=sha256(anchor_bytes).hexdigest():raise ValueError("Original registered near-cutoff pool changed.")
    windows=[]
    for native,old in zip(anchor["windows"],parent["windows"]):
        if old["span_um"]!=native["span_um"]:raise ValueError("Different physical transverse boxes.")
        result=reduce_window(a.raw,native,previous_sector=old,folder_name=CACHE,
                             offsets=shifts(a.raw,old["span_um"]),counts=(2,4,8,16))
        windows.append(result)
    result=dict(protocol_sha256=digest(PROTOCOL),previous_sector_sha256=sha256(parent_bytes).hexdigest(),
                cladding_transverse_k_fractions=list(FRACTIONS),windows=windows)
    a.output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

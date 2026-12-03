"""Package the four measured ring spectra and their original power/phase validity masks."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest

SOURCES = {
    "r20": "ring-matched-wall-device.json", "r24": "ring-matched-wall-r24-device.json",
    "r24-long": "ring-r24-duration.json", "r28": "ring-r28-device.json",
}


def package(folders, output):
    wave = None
    manifest = {}
    for (key, source), path in zip(SOURCES.items(), folders, strict=True):
        receipt = ROOT/"docs/verification"/source
        measured = json.loads(receipt.read_bytes())
        record = path/"z-registered-spectra.npz"
        if digest(record) != measured["dense_local_spectra_sha256"]:
            raise ValueError(f"The native spectrum changed for {key}.")
        with np.load(record, allow_pickle=False) as a:
            wavelengths = a["wavelength_um"]*1000
            if wave is not None and not np.array_equal(wave,wavelengths):
                raise ValueError("The native wavelength axes differ.")
            wave = wavelengths
            s = a["common_s"][-1]
            if s.shape != (len(wave),4):
                raise ValueError("Invalid final native window or channel order.")
            if tuple(a["channels"].tolist()) != ("reflection","through","drop","add_side"):
                raise ValueError("The native port order differs.")
            port_samples = {}
            for name,mask,value in (("power",a["native_power_mask"],abs(s)**2),
                                    ("phase",a["native_phase_mask"],np.angle(s))):
                if not np.all(np.isfinite(value[mask])):
                    raise ValueError("Invalid accepted field values.")
                port_samples[name] = {str(port): [float(v) if good else None for v,good in zip(value[:,j], mask[:,j], strict=True)]
                                      for j,port in enumerate(a["channels"])}
        clock = measured["native_timings"]["plus-half"]
        manifest[key] = dict(receipt_sha256=digest(receipt), complete_spectrum_sha256=digest(record),
                             steps=clock["steps"], simulated_time_fs=clock["simulated_time_fs"], samples=port_samples)
    doc = dict(schema=1, description="Each measured run contains channel arrays indexed by wavelength_nm. Power is the dimensionless modal power fraction. Phase is radians at the common physical port planes. A null retains an excluded sample from the original power or phase validity mask. Every finite value is stored at full measured floating-point precision.",
               wavelength_nm=wave.tolist(), runs=manifest)
    with output.open("wb") as out, gzip.GzipFile(filename="",mode="wb",fileobj=out,mtime=0,compresslevel=9) as blob:
        blob.write((json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("r20","r24","r24_long","r28","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    package((a.r20,a.r24,a.r24_long,a.r28),a.output)

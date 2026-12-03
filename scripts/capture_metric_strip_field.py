"""Publish the signed native output strip Ey and physical observation mesh from an immutable field file."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from scripts.measure_finite_metric import sha


def capture(receipt,wavelength_um=None):
    meta=json.loads(receipt.read_bytes())
    raw=receipt.with_suffix(".npz")
    if meta["role"]!="device" or meta["raw_sha256"]!=sha(raw):
        raise ValueError("The original grating device archive is required.")
    with np.load(raw,allow_pickle=False) as data:
        values=data["output"][-1,:,1,0]
        y=data["port_y_edges_um"];z=data["port_z_edges_um"]
        if values.shape!=(len(data["wavelength_um"]),len(y)-1,len(z)-1):
            raise ValueError("Native sample dimensions do not match the physical plane.")
        wave=data["wavelength_um"]
        if wavelength_um is not None:
            matching=np.flatnonzero(np.isclose(wave,wavelength_um,rtol=0.,atol=1e-12))
            if len(matching)!=1:raise ValueError("The requested wavelength is absent or ambiguous.")
            values=values[matching];wave=wave[matching]
        combined=np.ascontiguousarray(np.stack((values.real,values.imag),axis=1),dtype="<f4")
        if not np.isfinite(combined).all():
            raise ValueError("A native guide phasor is nonfinite.")
        ys=y[:-1];zs=(z[:-1]+z[1:])/2
        # Nearest-sample footprints clipped to the physical monitor aperture.
        borders=lambda a,e:np.r_[e[0],(a[:-1]+a[1:])/2,e[-1]].tolist()
        return dict(schema=1,field="Ey",complex_order=["real","imaginary"],coordinate_unit="µm",
                    amplitude_unit="native pulse phasor, arbitrary units",plane_x_um=meta["output_x_lower_edge_um"],
                    source_key="output[-1, wavelength, 1, 0, y, z]",source_sha256=sha(raw),
                    wavelength_um=wave.tolist(),sample_y_um=ys.tolist(),sample_z_um=zs.tolist(),
                    pixel_y_edges_um=borders(ys,y),pixel_z_edges_um=borders(zs,z),shape=list(combined.shape),
                    encoding="little-endian float32, C order wavelength/quadrature/y/z",payload=base64.b64encode(combined.tobytes()).decode("ascii"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--receipt",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--wavelength-um",type=float)
    a=p.parse_args();result=capture(a.receipt,a.wavelength_um)
    with a.output.open("x") as fp:json.dump(result,fp,separators=(",",":"),allow_nan=False);fp.write("\n")

"""Export incident-normalized first-pass radial field phasors and their signed projections."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from scripts.reduce_ring_directional_cuts import (
    ANGLES, WAVES, WINDOWS, flux, incident, load_stage, sha, split, window,
)


def fields(data, record):
    mesh = record["mesh"]
    meta, ref = load_stage(data, mesh, "bottom-reference")
    info, device = load_stage(data, mesh, "plus-half")
    if record["stages"] != [meta, info]:
        raise ValueError("Field identities and timings do not match")
    diff = device["cuts"][:, :-1] - ref["cuts"][:, :-1].astype(float)
    with np.load(data/f"r{mesh}-plus-half.npz") as raw:
        axes = {k:raw[k] for k in ("u_um", "z_um")}
    result = []
    for i, gate in enumerate(record["passages"]):
        cut = (i//2)*3
        samples = diff[:, cut:cut+3]
        planes = []
        for wi,w in enumerate(WAVES):
            pulse = window(ref["time_um_c"], gate["centre_um_c"], 17, w)
            centre = (pulse @ samples.reshape(len(pulse), -1)).reshape(samples.shape[1:])/incident(ref,w)
            ccw, cw = split(centre, 24)
            powers = flux(np.stack((centre[1], ccw, cw)), 1/mesh)
            reported = gate["waves"][wi]["windows"][WINDOWS.index((17,0))]
            expected = [reported["net"], *reported["orders"][1]["signed_flux"]]
            np.testing.assert_allclose(powers, expected, rtol=1e-8, atol=1e-14)
            planes.append([centre[1],ccw,cw])
        result.append(planes)
    return dict(**axes, angle_deg=np.repeat(ANGLES,2), wavelength_um=WAVES,
                arrival_window=np.tile(["ccw","cw"],len(ANGLES)),
                centre_um_c=[g["centre_um_c"] for g in record["passages"]],
                component=["-Er","Ez","-Hr","Hz"], observation=["direct","ccw_m24","cw_m24"],
                field=np.asarray(result), axes=["gate","wavelength","observation","component","u","z"])


def table(records):
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["cells_per_um","angle_deg","gate","wavelength_nm","halfwidth_um_c",
                     "offset_um_c","CCW_real","CCW_imag","CW_real","CW_imag","net_signed_flux",
                     "angular_m24_CCW_flux","angular_m24_CW_flux","packet_pass","m24_heldout_pass",
                     "angular_signs_consistent","junction"])
    for record in records:
        for gate in record["passages"]:
            for band in gate["waves"]:
                for row in band["windows"]:
                    a = row["orders"][1]
                    writer.writerow([record["mesh"], gate["angle_deg"], gate["path"],
                                     band["wavelength_um"]*1000, row["half"], row["offset"],
                                     *row["overlap_ri"][0], *row["overlap_ri"][1], row["net"],
                                     *a["signed_flux"], row["packet"], a["check"], a["sign_consistent"],
                                     gate["angle_deg"] in (-90,90)])
    return text.getvalue()


GUIDE = """Loaded 3.1 um ring, first-transit fields. Read each NPZ with numpy.load(allow_pickle=False).
The complex field axes are [arrival gate, wavelength, observation, component, inward u, height z].
For instance field[4,1,0,0] is the observed inward electric field at the east cut in the
counterclockwise arrival window, at the exact Ansys wavelength. Rows 4 and 5 observe the same
location at different times. The device and straight reference use identical physical cuts.
The complex fields are the DFT of their difference, exp(+i omega t), divided by the full
incoming modal spectrum. Windows are centred on group delay, halfwidth 17 um/c and no shift.
The direct observation is independent of the two flanking planes. The other two are angular
estimates from those planes with +/-24 angular order. Use the signed flux to test those estimates.
The CSV includes all nine windows and both frequencies. Its complex amplitudes are from the fixed
1550 nm straight TE receiver, with the same normalization as the fields. A positive net flux
means CCW viewed from +z. Keep opposite signs, low amplitudes and failed flags visible.
A single row is a time-gated diagnostic, not a steady-state port parameter, a unique scattering
site, a calibrated backscatter coefficient or a qualified guided-mode fraction. The top and bottom
cuts include a bus. Compare simultaneous directions only inside the same gate.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("archive",type=Path)
    args = p.parse_args()
    report = json.loads(gzip.decompress((args.data/"directional-measurements.json.gz").read_bytes()))
    records = report["records"]
    with ZipFile(args.archive, "x", compression=ZIP_DEFLATED) as output:
        output.writestr("README.txt", GUIDE)
        output.writestr("directional-windows.csv", table(records))
        for record in records:
            payload = io.BytesIO()
            np.savez(payload, **fields(args.data, record))
            output.writestr(f"r{record['mesh']}-fields.npz", payload.getvalue())
    print(sha(args.archive))


if __name__ == "__main__":
    main()

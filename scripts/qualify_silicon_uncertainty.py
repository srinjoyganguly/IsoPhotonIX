"""Check the two silicon tables against the authors' public 295 K absorption observations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from backend.material_comparison import compare_optical_tables

ROOT = Path(__file__).resolve().parents[1]


def assess(archive):
    folder = ROOT/"docs/verification"
    protocol = folder/"silicon-experimental-uncertainty-protocol.json"
    registered = json.loads(protocol.read_bytes())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != registered["sources"]["source_sha256"]:
        raise ValueError("The supplied archive differs from the data published by ISFH.")
    with ZipFile(archive) as content:
        if content.namelist() != ["alphaSi_data.txt"]:
            raise ValueError("Expected the original authors' absorption table.")
        lines = content.read("alphaSi_data.txt").decode("latin1").splitlines()
    tables = [{},{}]
    section = None
    for line in lines:
        values = line.strip().split("\t")
        if values == ["lambda [nm]", "alpha [1/cm]", "urel(alpha) k=2 [%]"]:
            section = 0
        elif values == ["lambda [nm]", "cT [1/K]"]:
            section = 1
        elif section is not None and values[0].isdigit():
            tables[section][int(values[0])] = list(map(float,values[1:]))
    left = json.loads((ROOT/"examples/material-fit/silicon-295K.json").read_bytes())
    right = json.loads((folder/"material-fit-independent-silicon.json").read_bytes())
    report = compare_optical_tables(left,right,k_step_left=1e-7,k_step_right=.001)["published_uncertainty"]
    for row in report["rows"]:
        nm = row["wavelength_nm"]
        alpha, percentage = tables[0][nm]
        temperature_coefficient, = tables[1][nm]
        if (alpha,percentage,temperature_coefficient) != (row["alpha_cm_inverse"],row["expanded_uncertainty_percent"],row["temperature_coefficient_per_K"]):
            raise ValueError("The packaged experimental observation differs from the authors' data.")
        # Recover attenuation in m^-1 from the complex propagation constant of a plane wave.
        beta_imag = (2*math.pi/(nm*1e-9))*row["schinke_k_from_alpha"]
        if not math.isclose(2*beta_imag,100*alpha,rel_tol=1e-12):
            raise ValueError("Independent SI-unit intensity attenuation disagrees.")
        lower,upper = row["schinke_k_interval_295K"]
        if not math.isclose((upper-lower)/(2*row["schinke_k_from_alpha"]),percentage*.01,rel_tol=1e-12):
            raise ValueError("Expanded relative uncertainty was converted incorrectly.")
    reverse = compare_optical_tables(right,left)["published_uncertainty"]
    if reverse["rows"] != report["rows"] or reverse["schinke_table_side"] != "second":
        raise ValueError("The metrology comparison depends on table ordering.")
    edited = dict(right,k=[k*.99 for k in right["k"]])
    if "published_uncertainty" in compare_optical_tables(left,edited):
        raise ValueError("Edited optical constants must not inherit the experimental provenance.")
    return dict(protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),comparison=report,
                maximum_k_difference_from_independent_transcription=max(abs(row["schinke_transcribed_k"]-row["schinke_k_from_alpha"]) for row in report["rows"]),
                source_file="alphaSi_data.txt",verified_observations=len(report["rows"]),reversed_tables_pass=True,
                altered_input_withholds_source_claim=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=assess(args.archive)
    with args.output.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")

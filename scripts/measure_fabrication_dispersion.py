"""Compute and compare a measured SEM guide across the physical wavelengths of Dwivedi Fig. 7."""
import argparse
import hashlib
import json
from pathlib import Path

WAVES = (1.53,1.54,1.55,1.56,1.57)
ROOT = Path(__file__).resolve().parents[1]


def acquire(folder):
    from scripts.qualify_sem_indices import materials, solve, PUBLISHED
    folder.mkdir(exist_ok=True, parents=True)
    for sample in PUBLISHED["measurement"]:
        width = sample["bottom_nm"]
        for wave in WAVES:
            target = folder/f"guide-{width}-{round(wave*1000)}.json"
            if target.exists():
                continue
            si, oxide = materials(wave)
            row = solve(width/1000,.211,14,3.,False,2,top=(width-21.7)/1000,
                        wavelength=wave,core=si,cladding=oxide,guess=si*.998)
            row.update(wavelength_um=wave,base_nm=width,top_nm=width-21.7,si=si,oxide=oxide)
            if row["quasi_te_fraction"] < .8:
                raise ValueError("The native solution did not identify the registered quasi-TE family.")
            with target.open("x") as out:
                json.dump(row,out,indent=2,allow_nan=False)
                out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    acquire(args.folder)

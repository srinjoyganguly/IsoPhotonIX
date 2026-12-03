"""Rerun measured-size SEM guides with the separately registered illustrated upper facets."""
import argparse
import json
from pathlib import Path

from scripts.qualify_sem_indices import materials, solve


def acquire(folder):
    root=Path(__file__).resolve().parents[1]
    shapes=json.loads((root/"docs/verification/sem-faceted-outline.json").read_bytes())["profiles"]
    folder.mkdir(parents=True,exist_ok=True)
    for n,span,flip in [(8,3.,False),(14,3.,False),(14,4.,True)]:
        for s in shapes:
            width=s["bottom_width_nm"]
            shape=[[h,l/1000,r/1000] for h,l,r in s["profile"]]
            if n==14 and span==3. and width==470:
                # Exercise the general pipeline using a known straight-sided trapezoid.
                profiles=[("control",[[0,-.235,.235],[1,-.22415,.22415]]),("facets",shape)]
            else:
                profiles=[("facets",shape)]
            for label,profile in profiles:
                for wave in (1.545,1.55,1.555):
                    target=folder/f"{label}-{width}-{n}-{span}-{round(wave*1000)}.json"
                    if target.exists():
                        continue
                    core,clad=materials(wave)
                    result=solve(width/1000,.211,n,span,flip,2,profile=profile,wavelength=wave,
                                 core=core,cladding=clad,guess=core*.998)
                    if result["quasi_te_fraction"]<.8:
                        raise ValueError("The fundamental quasi-TE field is ambiguous.")
                    result.update(base_nm=width,wavelength_um=wave,shape=label)
                    with target.open("x") as stream:
                        json.dump(result,stream,indent=2,allow_nan=False)
                        stream.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    acquire(p.parse_args().folder)

"""Verify geometric and numerical controls and compare the faceted guides with the original trapezoids."""
import argparse
import hashlib
import json
from pathlib import Path


def assess(folder):
    root=Path(__file__).resolve().parents[1]
    d=root/"docs/verification"
    profiles=json.loads((d/"sem-faceted-outline.json").read_bytes())["profiles"]
    original=json.loads((d/"independent-sem-index.json").read_bytes())["profiles"]
    result=[]
    for source,base in zip(profiles,original,strict=True):
        w=source["bottom_width_nm"]
        assert w==base["bottom_nm"]
        grids=[]
        for n,span in [(8,3.),(14,3.),(14,4.)]:
            raw=[json.loads((folder/f"facets-{w}-{n}-{span}-{nm}.json").read_bytes()) for nm in (1545,1550,1555)]
            assert all(r["base_nm"]==w and abs(r["core_area_um2"]-r["analytic_area_um2"])<1e-12 for r in raw)
            neff=[r["neff"] for r in raw]
            grids.append(dict(cells_over_height=n,span_um=span,flipped_diagonal=raw[0]["flipped_diagonal"],
                neff=neff[1],ng=neff[1]-1.55*(neff[2]-neff[0])/.010,area_um2=raw[1]["core_area_um2"],
                min_quasi_te=min(r["quasi_te_fraction"] for r in raw),worker_seconds=sum(r["elapsed_s"] for r in raw)))
        limits=base["results"]
        comparison={}
        for obs in ("neff","ng"):
            ref=limits[obs];value=grids[-1][obs]
            comparison[obs]=dict(trapezoid=ref["simulated"],faceted=value,measured=ref["measured"],
                measured_halfwidth=ref["quoted_half_width"],within_published_interval=abs(value-ref["measured"])<=ref["quoted_half_width"],
                facet_minus_trapezoid=value-ref["simulated"],mesh_change=grids[1][obs]-grids[0][obs],
                window_and_diagonal_change=grids[2][obs]-grids[1][obs])
        result.append(dict(base_nm=w,flat_top_nm=source["flat_top_width_nm"],height_nm=source["measured_height_nm"],
            independent_top_sem_nm=585. if w==606.7 else None,
            largest_side_pixel_residual=max(source[k]["max_pixel_residual"] for k in ("left_pixels","right_pixels")),
            grids=grids,comparison=comparison))
    control=[]
    for nm,delta in ((1545,-5.),(1550,0.),(1555,5.)):
        new=json.loads((folder/f"control-470-14-3.0-{nm}.json").read_bytes())
        old=json.loads((folder.parent/f"w470-h14-s3.0-flip0-d{delta:.1f}.json").read_bytes())
        control.append(abs(new["neff"]-old["neff"]))
    if max(control)>1e-8:raise ValueError("The independent general polygon fails the original trapezoid control.")
    return dict(protocol_sha256=hashlib.sha256((d/"sem-faceted-outline-protocol.json").read_bytes()).hexdigest(),
                original_trapezoid_replay_max_index_error=max(control),profiles=result,
                scope="Dimensions in the upper simulated figure use known measured bottom widths and heights. Its illustrated top flats differ from the independent SEM annotation, so this experiment measures geometry sensitivity and does not certify the process sidewall.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.output.open("x") as f:
        json.dump(assess(args.folder),f,indent=2,allow_nan=False);f.write("\n")

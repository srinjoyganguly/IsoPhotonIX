"""Derive a geometric sensitivity case from the drawn mode-solver outline in Dwivedi Fig. 6."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def find_side(image, window, top, bottom):
    a,b=window
    ys=np.arange(int(np.ceil(top))+2,int(np.floor(bottom))-1)
    observed=[]
    for y in ys:
        brightness=image[y,a:b].max(axis=1).astype(float)
        if brightness.min()>180:
            raise ValueError("The registered side window lost its dark contour.")
        x=np.flatnonzero(brightness<=brightness.min()+6)
        observed.append(a+float(np.median(x)))
    # Continuous broken line. Pick the vertex between the upper facet and the long sidewall.
    candidates=[]
    for knot in np.arange(top+4,top+22,.25):
        matrix=np.column_stack([np.ones_like(ys), ys-top, np.maximum(0,ys-knot)])
        coeff,_,_,_=np.linalg.lstsq(matrix,observed,rcond=None)
        residual=np.abs(matrix@coeff-observed)
        candidates.append((float(np.sum(residual**2)),knot,coeff,float(residual.max())))
    _,knot,c,error=min(candidates,key=lambda v:v[0])
    def evaluate(y):
        return float(c[0]+c[1]*(y-top)+c[2]*max(0.,y-knot))
    return dict(y=[float(top),float(knot),float(bottom)],x=[evaluate(top),evaluate(knot),evaluate(bottom)],
                max_pixel_residual=error)


def extract(im):
    if im.shape!=(529,1393,3) or hashlib.sha256(im.tobytes()).hexdigest()!="1cf7fb8e6875f004b1d7b53f1a63d6d94cb7155a6d7b5f86a317233ea74ed6a8":
        raise ValueError("Expected the original native RGB of Figure 6.")
    cases=[(470,85.,149.,(101,128),(257,284)), (606.7,78.,142.5,(489,520),(692,724)),
           (805,91.,165.,(959,1000),(1251,1293))]
    results=[]
    for width,top,bottom,left,right in cases:
        le,ri=(find_side(im,k,top,bottom) for k in (left,right))
        lengths=sorted(set([*le["y"],*ri["y"]]),reverse=True)
        base_px=ri["x"][-1]-le["x"][-1]
        center=(ri["x"][-1]+le["x"][-1])/2
        profile=[[float((bottom-y)/(bottom-top)),
                  float((np.interp(y,le["y"],le["x"])-center)*width/base_px),
                  float((np.interp(y,ri["y"],ri["x"])-center)*width/base_px)] for y in lengths]
        results.append(dict(bottom_width_nm=width,measured_height_nm=211,profile=profile,
                      left_pixels=le,right_pixels=ri,flat_top_width_nm=profile[-1][2]-profile[-1][1]))
    return dict(source="Dwivedi Fig. 6 simulated outlines, scaled using SEM dimensions; experimental contours are not inferred",
                protocol_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/"docs/verification/sem-faceted-outline-protocol.json").read_bytes()).hexdigest(),
                columns=["normalized_height_above_base","left_nm","right_nm"],profiles=results)


if __name__=="__main__":
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raster",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    r=extract(np.asarray(Image.open(args.raster).convert("RGB")))
    with args.output.open("x") as stream:
        json.dump(r,stream,indent=2,allow_nan=False);stream.write("\n")

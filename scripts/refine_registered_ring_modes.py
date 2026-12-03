"""Test whether a matched ring registration approaches a refined, fixed-material local optical solution."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from scripts.audit_ring_filed_mode import FSP_SHA,ROOT,verified
from scripts.loaded_ring_x_registration import digest
from scripts.ring_vertical_registration import case

REFINEMENTS=[(m,1.45) for m in (24,32,48,64,80,96)]+[(64,1.65)]


def stem(mesh,crop,shift):
    return f"r{mesh}-crop{crop}-z{shift:g}"


def figures(v):
    return {"straight_continuous":v["straight"]["continuous"],"straight_full":v["straight"]["full"],
        "bend_positive":v["curved"]["1"]["mode"]["neff"],"bend_negative":v["curved"]["-1"]["mode"]["neff"]}


def calculate(original,public,data,mesh,crop,shift):
    if int(next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")).split()[1])<6*1024**2:
        raise MemoryError("The declared 6 GiB availability check failed.")
    start=time.monotonic();b=verified(public,FSP_SHA)
    wave=json.loads((ROOT/"docs/verification/ring-filed-mode.json").read_bytes())["wave_um"]
    r=case(original,b,mesh,wave,shift,crop,clock_mesh=24)
    result=dict(mesh=mesh,crop_um=crop,physical_z_shift_um=shift/mesh,shift_cells=shift,
        values=figures(r),tracked=all(r["curved"][str(s)]["tracked"] for s in (-1,1)),
        branch_overlaps={str(s):r["curved"][str(s)]["mode"]["E_overlap"] for s in (-1,1)},
        cpu_wall_s=time.monotonic()-start,peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (data/(stem(mesh,crop,shift)+".json")).write_text(json.dumps(result,indent=2)+"\n")


def review(data):
    folder=ROOT/"docs/verification"
    source=folder/"ring-vertical-registration.json";old=json.loads(source.read_bytes())
    get=lambda m,c,s:json.loads((data/(stem(m,c,s)+".json")).read_bytes())
    rows={stem(m,c,s):get(m,c,s) for m,c in REFINEMENTS for s in (0,.5)}
    vals=lambda m,c,s:get(m,c,s)["values"]
    maximum=0.;summaries={}
    for k in vals(24,1.45,0):
        coarse=[vals(24,1.45,s)[k] for s in (0,.5)]
        for i,name in enumerate(("zero","filed_registration")):
            maximum=max(maximum,abs(coarse[i]-figures(old["cases"]["r24_crop1.45"][name])[k]))
        limit=[vals(m,1.45,s)[k] for m in (80,96) for s in (0,.5)]
        spread=max(limit)-min(limit)
        aperture=max(abs(vals(64,1.45,s)[k]-vals(64,1.65,s)[k]) for s in (0,.5))
        gain=[abs(coarse[0]-v)-abs(coarse[1]-v) for v in limit]
        stable=bool(spread<=.002 and aperture<=.0008 and all(v["tracked"] for v in rows.values()))
        outcome="unresolved"
        if stable:
            if min(gain)>=.001:outcome="half-cell closer"
            elif max(gain)<=-.001:outcome="zero closer"
        summaries[k]=dict(r80_r96_range=[min(limit),max(limit)],r80_r96_span=spread,
            r64_crop_sensitivity=aperture,r24_zero=coarse[0],r24_half=coarse[1],
            r24_absolute_error_reduction_interval=[min(gain),max(gain)],qualified_finite_bracket=stable,classification=outcome)
    if maximum>2e-6:raise ValueError("Synthetic integer lattice did not reproduce native r24.")
    return dict(protocol_sha256=digest(folder/"ring-local-refinement-protocol.json"),source_sha256=digest(Path(__file__)),
        shared_operator_sha256=digest(ROOT/"scripts"/"ring_vertical_registration.py"),commercial_source_field_sha256=FSP_SHA,
        frozen_coarse_sha256=digest(source),maximum_r24_duplicate_index_difference=maximum,cases=rows,local_refinement=summaries,
        scope="Two placements of the identical physical waveguide on refined uniform Yee lattices, with fixed bulk indices. The finite bracket bounds these tested auxiliary operators, not the full loaded Cartesian FDTD or its commercial wavelength.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("original",type=Path);p.add_argument("public",type=Path);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--case",nargs=3,metavar=("MESH","CROP","Z"));a=p.parse_args();a.data.mkdir(parents=True,exist_ok=True)
    if a.case:
        m,c,s=a.case;calculate(a.original,a.public,a.data,int(m),float(c),float(s))
    else:
        for m,c in REFINEMENTS:
            for s in (0,.5):
                name=stem(m,c,s);target=a.data/(name+".json")
                if target.exists():continue
                with (a.data/(name+".log")).open("w") as log:
                    subprocess.run([sys.executable,"-m","scripts.refine_registered_ring_modes",*[str(v) for v in
                        (a.original,a.public,a.data,a.output)],"--case",str(m),str(c),str(s)],check=True,stdout=log,stderr=subprocess.STDOUT)
                print(name,"complete",flush=True)
        a.output.write_text(json.dumps(review(a.data),separators=(",",":"),allow_nan=False)+"\n")

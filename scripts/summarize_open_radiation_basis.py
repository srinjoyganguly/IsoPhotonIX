"""Compare the two independent transverse windows using only native, physically anchored port gauges."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.probe_open_radiation_basis import COUNTS, PROTOCOL, TIDY, digest, joint, original, pair, write


def signed(sample):
    return np.asarray(sample["S_re"])+1j*np.asarray(sample["S_im"])


def compare(raw):
    windows=(6.,7.5)
    files=[raw/"radiation-basis"/f"w{s}-measure.json" for s in windows]
    measures=[json.loads(f.read_bytes()) for f in files]
    folders=[original(raw,s)[0] for s in windows]
    phases=[];overlaps=[]
    with np.load(folders[0]/"arrays.npz",allow_pickle=False) as a, np.load(folders[1]/"arrays.npz",allow_pickle=False) as b:
        side=(b["E"].shape[-1]-a["E"].shape[-1])//2
        assert a["E"].shape[-1]+2*side==b["E"].shape[-1] and side>0
        for port in range(6):
            i,j=divmod(port,3)
            ref=joint({q:a[q][i,j] for q in ("E","H")})
            observed=joint({q:b[q][i,j,:,side:-side,side:-side] for q in ("E","H")})
            overlap=np.vdot(ref,observed)
            overlaps.append(float(abs(overlap)));phases.append(overlap/abs(overlap))
    gauge=np.array(phases)
    def aligned(s,index):
        result=signed(s)
        return result if index==0 else gauge[:,None]*result*gauge.conj()[None,:]
    intervals=[];window_checks=[]
    for item,span in zip(measures,windows):
        for old,new in zip(item["steps"],item["steps"][1:]):
            if "unavailable" in old or "unavailable" in new:continue
            delta=signed(new)-signed(old)
            for port in (2,5):
                t=abs(delta[(port+3)%6,port]);r=abs(delta[port,port])
                intervals.append(dict(window_um=span,from_aux=old["auxiliary"],to_aux=new["auxiliary"],
                                    physical_input=port,through_change=float(t),reflection_change=float(r),stable=bool(max(t,r)<=.02)))
    for count,x,y in zip(COUNTS,measures[0]["steps"],measures[1]["steps"]):
        if "unavailable" in x or "unavailable" in y:continue
        delta=aligned(y,1)-aligned(x,0)
        for port in (2,5):
            through=float(abs(delta[(port+3)%6,port]));reflection=float(abs(delta[port,port]))
            gates=[sample["gates"][port] for sample in (x,y)]
            changes=[v["stable"] for v in intervals if v["to_aux"]==count and v["physical_input"]==port]
            window_checks.append(dict(auxiliary=count,physical_input=port,
                   common_gauge_through_change=through,common_gauge_reflection_change=reflection,
                   two_windows_stable=max(through,reflection)<=.02,
                   all_native_gates=all(all(row.values()) for row in gates),
                   both_windows_satisfy_last_basis_increment=len(changes)==2 and all(changes),
                   absolute_scattering_phase="withheld pending independent third-mode excitation"))
    return dict(protocol_sha256=digest(PROTOCOL),independent_tidy_reference_sha256=digest(TIDY),
        native_window_seconds={str(s):sum(json.loads(p.read_bytes())["seconds"] for p in (raw/"radiation-basis"/f"w{s}").glob("*.json")) for s in windows},
        measured=measures,physical_port_field_overlaps=overlaps,field_gauge_factors=[pair(v) for v in gauge],
        successive_basis_intervals=intervals,third_input_window_checks=window_checks,
        physical_ports="Three terminal modes from each measured native open cross-section. Auxiliary fields are internal outgoing basis states; recorded S is 6 by 6.",
        sources={p.name:digest(p) for p in (Path("backend/open_vector_modes.py"),Path("backend/vector_eme.py"),Path("scripts/probe_open_radiation_basis.py"))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path);parser.add_argument("output",type=Path);args=parser.parse_args()
    write(args.output,compare(args.raw))

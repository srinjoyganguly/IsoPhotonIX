"""Transfer the independently reconstructed straight source operator to an isolated ideal bend."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_filed_mode import FSP_SHA,ROOT,area_operator,coordinates,numeric,overlap,verified,weights
from scripts.loaded_ring_x_registration import digest


def sample(eps, grids, wave, e, sign, pml):
    from tidy3d import ModeSpec
    from tidy3d.components.mode.solver import compute_modes
    y,z,yt,zt=grids
    grid=[np.r_[y,2*yt[-1]-y[-1]],np.r_[z,2*zt[-1]-z[-1]]]
    u,v,w=eps;zero=np.zeros_like(w)
    spec=ModeSpec(num_modes=8,num_pml=(pml,pml),precision="double",**({"bend_radius":3.1*sign,"bend_axis":1} if sign else {}))
    fields,n,_=compute_modes(eps_cross=[u,zero,zero,zero,v,zero,zero,zero,w],coords=grid,freq=299792458e6/wave,
                              mode_spec=spec,precision="double",plane_center=(3.6,.09),direction="+")
    quadr=[weights(yt[1:],z),weights(y,zt[1:])]
    inside=(abs(yt[1:]-3.6)[:,None]<.35)&(abs(z-.09)[None,:]<.24)
    modes=[]
    for j,idx in enumerate(n):
        E=list(fields[0,:2,:,:,0,j])
        power=abs(E[0])**2*quadr[0]
        modes.append(dict(index=j,neff=float(idx.real),imag_neff=float(idx.imag),E_overlap=overlap(E,e,quadr),
                          core_neighborhood_Ey=float(power[inside].sum()/power.sum())))
    modes.sort(key=lambda m:-m["E_overlap"])
    top=modes[0]
    return dict(mode=top,runner_up_E_overlap=modes[1]["E_overlap"],modes_solved=len(n),
        tracked=bool(top["E_overlap"]>=.90 and top["core_neighborhood_Ey"]>=.55 and top["E_overlap"]-modes[1]["E_overlap"]>=.15))


def run(path):
    b=verified(path,FSP_SHA)
    directory=ROOT/"docs"/"verification"
    previous=directory/"ring-filed-mode.json";base=json.loads(previous.read_bytes())
    budget_file=directory/"ring-detuning-budget.json";budget=json.loads(budget_file.read_bytes())
    coord=coordinates(b); ref=[numeric(b,"E yComp")[1:,:],numeric(b,"E zComp")[:,1:]]
    native=[numeric(b,"index yComp")[1:,:]**2,numeric(b,"index zComp")[:,1:]**2,numeric(b,"index xComp")**2]
    ops={"native":native,"area_filed_bulk":area_operator(coord,base["native_core_n"],base["native_substrate_n"]),
         "area_const_bulk":area_operator(coord,3.48,1.44)}
    rows={}
    for pml in (0,4,6):
        for sign in (0,-1,1):
            row={k:sample(v,coord,base["wave_um"],ref,sign,pml) for k,v in ops.items()}
            rows[pml,sign]=row
            print("PML",pml,"curvature sign",sign,[(k,v["tracked"]) for k,v in row.items()],flush=True)
    summaries={}
    for other in ("area_filed_bulk","area_const_bulk"):
        delta={k:v["native"]["mode"]["neff"]-v[other]["mode"]["neff"] for k,v in rows.items()}
        pml_shift=max(abs(delta[4,s]-delta[6,s]) for s in (-1,1))
        orientation=max(abs(delta[p,1]-delta[p,-1]) for p in (4,6))
        tracks=all(row[key]["tracked"] for (p,_),row in rows.items() if p in (4,6) for key in ("native",other))
        eligible=bool(tracks and pml_shift<=.0005 and orientation<=.001)
        wavelength=budget["peaks"]["vendor"]["peaks_um"][1]
        predicted=[1000*wavelength*delta[p,s]/g["loaded_group_index"] for p in (4,6) for s in (-1,1)
                   for k in ("vendor","r24-plus-half-t1") for g in budget["peaks"][k]["slopes"]]
        summaries[other]=dict(delta_neff={f"pml{p}_sign{s}":v for (p,s),v in delta.items()},tracked=tracks,
            max_boundary_delta=pml_shift,max_orientation_delta=orientation,qualified=eligible,
            conditional_peak_shift_nm=[min(predicted),max(predicted)] if eligible else None)
    return dict(source_sha256=digest(Path(__file__)),project_sha256=FSP_SHA,base_sha256=digest(previous),budget_sha256=digest(budget_file),
        protocol_sha256=digest(directory/"ring-bent-operator-protocol.json"),wave_um=base["wave_um"],r_um=3.1,
        local_operator_source="https://docs.flexcompute.com/projects/tidy3d/en/v2.11.2/api/_autosummary/tidy3d.ModeSpec.html",
        comparisons=summaries,results={f"pml{p}_sign{s}":v for (p,s),v in rows.items()},
        scope="Curvature of the sampled driven straight-port cross-section, isolated and ideal. Positive and negative curves probe registration. No bent vendor tensor, circulating vendor fields or absolute loaded-ring phase was supplied.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.project),separators=(",",":"),allow_nan=False)+"\n")

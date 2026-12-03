"""Time-step the independently identified Meep third mode and retain coherent incident subtraction."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np

from check_third_meep_source import PROTOCOL, digest
from measure_continuous_step import representation
from measure_open_vector_step_meep import APERTURES, area_file, faithful_stack, verified
from measure_vector_step_meep import CLAD,FREQ,PLANES


def launch_file(sources,width,mesh,span,refined):
    return (sources/f"w{width}-r{mesh}-span{span}"/"receipt.json" if refined
            else sources/f"w{width}"/"source.json")


def acquire(root, sources, widths, *, mesh=24, span=6., refined=False):
    folder=root/("THIRD-"+"-".join(str(w) for w in widths));folder.mkdir(exist_ok=True,parents=True)
    receipts={w:launch_file(sources,w,mesh,span,refined) for w in widths}
    admit={}
    signs={}
    for width,p in receipts.items():
        source=json.loads(p.read_bytes())
        if refined:
            binding=source["binding"]
            protocol=Path("docs/verification/vector-eme-third-meep-source-refinement-protocol.json")
            if (binding["protocol"]!=digest(protocol) or binding["core_width_nm"]!=width or binding["resolution"]!=mesh
                    or binding["span_um"]!=span or binding["aperture_um"]!=span-1):
                raise ValueError("Native source material, grid or signed aperture differs from the refined run.")
            sign=[1,1];archive=p.with_name("fields.npz")
        else:
            if mesh!=24 or span!=6.:
                raise ValueError("Original native source fields require their measured resolution and box.")
            sign=source["mirror_signs"];archive=p.with_name("native-source.npz")
        if source["fields_sha256"]!=digest(archive):raise ValueError("Native source fields changed.")
        selected=[c for c in source["candidates"] if c["admitted"]]
        if len(selected)!=1:raise ValueError(f"The physical {width} nm third-mode source failed one or more native admission controls.")
        admit[width]=selected[0]["band"];signs[width]=sign
    a,b=widths
    if signs[a]!=signs[b]:raise ValueError("The two third modes belong to different mirror sectors.")
    sy,sz=signs[a]
    sector=(mp.EVEN_Y if sy==1 else mp.ODD_Y)+(mp.EVEN_Z if sz==1 else mp.ODD_Z)
    origin=root/f"THIRD-{a}-{a}"
    reference=None if a==b else verified(origin)
    config=dict(widths_nm=list(widths),actual_source_band=admit[a],output_band=admit[b],mirror_signs=[sy,sz],
                source_identities={str(w):digest(p) for w,p in receipts.items()},protocol_sha256=digest(PROTOCOL),
                meep=mp.__version__,numpy=np.__version__,mesh=mesh,span_um=span,source_aperture_um=span-1,positions_um=PLANES,apertures_um=list(APERTURES),
                sources={f:digest(Path(f)) for f in ("scripts/measure_open_vector_step_meep.py","scripts/measure_third_meep_step.py",
                                                     "scripts/measure_continuous_step.py","scripts/check_third_meep_source.py")})
    if (folder/"receipt.json").exists():
        if verified(folder)["configuration"]!=config:raise ValueError("A previously acquired third-mode model changed.")
        return
    if list(folder.glob("*.npz")):raise ValueError("Partial acquisition needs inspection before retry.")
    src=mp.EigenModeSource(src=mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),center=mp.Vector3(-1.875),
           size=mp.Vector3(0,span-1,span-1),direction=mp.X,eig_band=admit[a],eig_parity=sector,eig_match_freq=True,eig_resolution=2*mesh)
    sim=mp.Simulation(cell_size=mp.Vector3(6,span,span),resolution=mesh,Courant=.5,k_point=mp.Vector3(),default_material=mp.Medium(epsilon=CLAD),
            sources=[src],eps_averaging=True,symmetries=[mp.Mirror(mp.Y,phase=sy),mp.Mirror(mp.Z,phase=sz)],
            boundary_layers=[mp.PML(.625,direction=mp.X),mp.PML(.5,direction=mp.Y),mp.PML(.5,direction=mp.Z)],
            **representation("binary-function",tuple(w/1000 for w in widths)))
    components=(mp.Ey,mp.Ez,mp.Hy,mp.Hz)
    monitors={};data={}
    for ap in APERTURES:
        size=mp.Vector3(0,ap,ap)
        field=[sim.add_dft_fields(list(components),[FREQ],center=mp.Vector3(x),size=size,yee_grid=False) for x in PLANES]
        flux=[sim.add_flux(FREQ,0,1,mp.FluxRegion(center=mp.Vector3(x),size=size,direction=mp.X)) for x in (PLANES[0],PLANES[-1])]
        monitors[ap]=field,flux
        data[ap]={k:[] for k in ("fields","native_alpha","native_scattered_alpha","native_k_cycles_per_um","native_net_flux",
                                  "native_scattered_input_flux","incident_flux_E","incident_flux_H")}
    def modal(flux,band):
        modes=sim.get_eigenmode_coefficients(flux,[band],eig_parity=sector,eig_resolution=2*mesh,eig_tolerance=1e-10)
        return modes.alpha[0,0].copy(),float(modes.kpoints[0].x)
    start=perf_counter();hist=[];times=[];deltas=[]
    try:
        sim.init_sim();eps,x,y,z,samples=faithful_stack(sim)
        if reference:
            for i,v in enumerate(x):
                straight=root/f"THIRD-{a if v<0 else b}-{a if v<0 else b}"
                if not (straight/"receipt.json").exists():raise ValueError("Both native material references must complete before the step.")
                with np.load(straight/"epsilon.npz",allow_pickle=False) as uniform:
                    difference=abs(eps[i]-uniform["epsilon"][i])
                    if v==0:difference=difference[abs(y)<=.14]
                    deltas.append(float(difference.max()))
            if max(deltas)>1e-6:raise ValueError("Native terminal material equivalence failed.")
        for it in range(2):
            if it==0:sim.run(until_after_sources=35)
            else:sim.run(until=30)
            times.append(sim.meep_time());hist.append(perf_counter()-start)
            for ap,(field,flux) in monitors.items():
                out=data[ap]
                out["fields"].append([[sim.get_dft_array(v,c,0).squeeze() for c in components] for v in field])
                selected=[modal(f,admit[w]) for f,w in zip(flux,widths)]
                out["native_alpha"].append([v[0] for v in selected]);out["native_k_cycles_per_um"].append([v[1] for v in selected])
                out["native_net_flux"].append([float(mp.get_fluxes(v)[0]) for v in flux])
                inc=sim.get_flux_data(flux[0])
                out["incident_flux_E"].append(inc.E.copy());out["incident_flux_H"].append(inc.H.copy())
                if reference:
                    with np.load(origin/area_file(ap),allow_pickle=False) as previous:
                        scattered=type(inc)(inc.E-previous["incident_flux_E"][it],inc.H-previous["incident_flux_H"][it])
                    sim.load_flux_data(flux[0],scattered)
                    out["native_scattered_alpha"].append(modal(flux[0],admit[a])[0])
                    out["native_scattered_input_flux"].append(float(mp.get_fluxes(flux[0])[0]))
                    sim.load_flux_data(flux[0],inc)
        steps=int(sim.timestep())
        np.savez_compressed(folder/"epsilon.npz",epsilon=eps,x=x,y=y,z=z)
        for ap,(fields,_) in monitors.items():
            grids=[sim.get_array_metadata(dft_cell=v)[1:] for v in fields]
            y,z,weights=grids[0]
            if not np.isclose(weights.sum(),ap**2) or any(not np.allclose(a,b) for g in grids[1:] for a,b in zip(g,grids[0])):
                raise ValueError("Mismatched field apertures on physical output planes.")
            np.savez_compressed(folder/area_file(ap),**data[ap],y=y,z=z,weights=weights,x_um=PLANES,times_um_c=times)
    finally:sim.reset_meep()
    packet=dict(configuration=config,actual_backend="Meep native CPU",actual_steps=steps,actual_cpu_wall_s=perf_counter()-start,
                full_grid_cells=[round(6*mesh),round(span*mesh),round(span*mesh)],physical_meep_time_um_c=times,elapsed_at_windows_s=hist,bulk_epsilon=samples,
                matched_uniform_max_epsilon_delta=deltas,cpu_affinity=sorted(os.sched_getaffinity(0)),
                artifacts={p.name:digest(p) for p in sorted(folder.glob("*.npz"))})
    (folder/"receipt.json").write_text(json.dumps(packet,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path);parser.add_argument("sources",type=Path);parser.add_argument("widths",nargs=2,type=int,choices=(460,500))
    parser.add_argument("--refined",action="store_true")
    parser.add_argument("--mesh",type=int,choices=(24,32),default=24);parser.add_argument("--span",type=float,choices=(6.,7.5),default=6.)
    args=parser.parse_args();mp.verbosity(0)
    acquire(args.root,args.sources,args.widths,mesh=args.mesh,span=args.span,refined=args.refined)

"""Acquire independent open-boundary 3D Meep fields and direct flux at three physical apertures."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np

from measure_continuous_step import representation
from measure_vector_step_meep import CLAD, CORE, FREQ, PLANES, digest


PROTOCOL=Path("docs/verification/vector-eme-meep-open-protocol.json")
APERTURES=(3.,4.,5.)
MESH=24


def key(pol,widths):
    return f"{pol}-" + "-".join(str(round(1000*w)) for w in widths)


def area_file(aperture):
    return f"aperture-{aperture:g}.npz"


def verified(folder):
    record=json.loads((folder/"receipt.json").read_bytes())
    for name,sha in record["artifacts"].items():
        if digest(folder/name)!=sha:raise ValueError("Recorded open-device observation was modified.")
    return record


def faithful_stack(sim):
    x=[-1.875,*PLANES,0.]
    regions=[mp.Volume(center=mp.Vector3(v),size=mp.Vector3(0.,5.,5.)) for v in x]
    maps=np.stack([sim.get_array(component=mp.Dielectric,vol=vol) for vol in regions])
    _,y,z,_=sim.get_array_metadata(vol=regions[0])
    samples={n:float(np.real(sim.get_epsilon_point(mp.Vector3(*point)))) for n,point in
        {"core_L":(-1.,0.,0.),"core_R":(1.,0.,0.),"oxide_below":(1.,0.,-.75),
         "oxide_above":(1.,0.,.75),"oxide_beside":(1.,.75,0.)}.items()}
    if any(abs(e-(CORE if n.startswith("core") else CLAD))>1e-7 for n,e in samples.items()):
        raise ValueError("Sampled silicon/oxide stack differs from the registered geometry.")
    return maps,np.asarray(x),y,z,samples


def acquire(raw,pol,widths):
    folder=raw/key(pol,widths);folder.mkdir(exist_ok=True,parents=True)
    config=dict(mesh=MESH,span_um=6.,transverse_absorber_um=.5,axial_absorber_um=.625,widths_um=list(widths),
                polarization=pol,wavelength_um=1.55,apertures_um=list(APERTURES),positions_um=PLANES,
                meep=mp.__version__,numpy=np.__version__,python=platform.python_version(),
                protocol_sha256=digest(PROTOCOL),sources={str(p):digest(p) for p in map(Path,
                  ("scripts/measure_open_vector_step_meep.py","scripts/measure_continuous_step.py","scripts/measure_vector_step_meep.py"))})
    if (folder/"receipt.json").exists():
        if verified(folder)["configuration"]!=config:raise ValueError("Open-step acquisition inputs changed.")
        return
    if any(folder.glob("*.npz")):raise ValueError("An uncertified open-device stage exists. Preserve it before retrying.")
    refs={}
    if widths[0]!=widths[1]:
        for w in widths:
            path=raw/key(pol,(w,w));refs[w]=(path,verified(path))
    te=pol=="TE"
    parity=mp.ODD_Y+mp.EVEN_Z if te else mp.EVEN_Y+mp.ODD_Z
    source=mp.EigenModeSource(src=mp.GaussianSource(FREQ,fwidth=.22,cutoff=3.5),center=mp.Vector3(-1.875),
                              size=mp.Vector3(0.,5.,5.),direction=mp.X,eig_band=1,eig_parity=parity,eig_match_freq=True)
    sim=mp.Simulation(cell_size=mp.Vector3(6.,6.,6.),resolution=MESH,Courant=.5,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=CLAD),eps_averaging=True,sources=[source],**representation("binary-function",widths),
        symmetries=[mp.Mirror(mp.Y,phase=-1 if te else 1),mp.Mirror(mp.Z,phase=1 if te else -1)],
        boundary_layers=[mp.PML(.625,direction=mp.X),mp.PML(.5,direction=mp.Y),mp.PML(.5,direction=mp.Z)])
    components=(mp.Ey,mp.Ez,mp.Hy,mp.Hz)
    fields,flux,outputs={}, {}, {}
    for ap in APERTURES:
        size=mp.Vector3(0.,ap,ap)
        fields[ap]=[sim.add_dft_fields(list(components),[FREQ],center=mp.Vector3(x),size=size,yee_grid=False) for x in PLANES]
        flux[ap]=[sim.add_flux(FREQ,0.,1,mp.FluxRegion(center=mp.Vector3(x),size=size,direction=mp.X)) for x in (PLANES[0],PLANES[-1])]
        outputs[ap]={k:[] for k in ("fields","native_alpha","native_scattered_alpha","native_net_flux","native_scattered_input_flux",
                                     "native_k_cycles_per_um","incident_flux_E","incident_flux_H")}
    def mode(probe):
        m=sim.get_eigenmode_coefficients(probe,[1],eig_parity=parity,eig_tolerance=1e-10)
        return m.alpha[0,0].copy(),float(m.kpoints[0].x)
    start=perf_counter();times=[];wall=[];deltas=[]
    try:
        sim.init_sim()
        eps,x,y,z,samples=faithful_stack(sim)
        if refs:
            base={}
            for w,(path,_) in refs.items():
                with np.load(path/"epsilon.npz",allow_pickle=False) as f:base[w]=f["epsilon"]
            for i,value in enumerate(x):
                delta=abs(eps[i]-base[widths[int(value>=0)]][i])
                if value==0:delta=delta[abs(y)<=.14]
                deltas.append(float(delta.max()))
            if max(deltas)>1e-6:raise ValueError(f"Open-device cross-section identity failed: {deltas}")
        initialized=perf_counter()-start
        for it in range(2):
            if it==0:sim.run(until_after_sources=35)
            else:sim.run(until=30)
            times.append(sim.meep_time());wall.append(perf_counter()-start)
            for ap in APERTURES:
                data=outputs[ap];ports=flux[ap]
                data["fields"].append([[sim.get_dft_array(probe,c,0).squeeze() for c in components] for probe in fields[ap]])
                native=[mode(probe) for probe in ports]
                data["native_alpha"].append([r[0] for r in native]);data["native_k_cycles_per_um"].append([r[1] for r in native])
                data["native_net_flux"].append([float(mp.get_fluxes(probe)[0]) for probe in ports])
                actual=sim.get_flux_data(ports[0]);data["incident_flux_E"].append(actual.E.copy());data["incident_flux_H"].append(actual.H.copy())
                if refs:
                    with np.load(refs[widths[0]][0]/area_file(ap),allow_pickle=False) as r:
                        diff=type(actual)(actual.E-r["incident_flux_E"][it],actual.H-r["incident_flux_H"][it])
                    sim.load_flux_data(ports[0],diff)
                    data["native_scattered_alpha"].append(mode(ports[0])[0]);data["native_scattered_input_flux"].append(float(mp.get_fluxes(ports[0])[0]))
                    sim.load_flux_data(ports[0],actual)
        steps=int(sim.timestep())
        np.savez_compressed(folder/"epsilon.npz",epsilon=eps,x=x,y=y,z=z)
        names=["epsilon.npz"]
        for ap in APERTURES:
            coords=[sim.get_array_metadata(dft_cell=probe) for probe in fields[ap]]
            y,z,weights=coords[0][1:]
            if not all(np.allclose(actual,reference,rtol=1e-12,atol=1e-13) for v in coords
                       for actual,reference in zip(v[1:],(y,z,weights))):
                raise ValueError("Physical aperture weights differ among port planes.")
            if not np.isclose(weights.sum(),ap**2):raise ValueError("Port area does not equal the prescribed physical square.")
            filename=area_file(ap);names.append(filename)
            np.savez_compressed(folder/filename,**outputs[ap],y=y,z=z,weights=weights,x_um=PLANES,times_um_c=times)
    finally:sim.reset_meep()
    record=dict(configuration=config,actual_backend="Meep native CPU",cpu_affinity=sorted(os.sched_getaffinity(0)),
        full_grid_cells=[144,144,144],physical_meep_time_um_c=times,actual_steps=steps,
        initialization_cpu_wall_s=initialized,elapsed_at_windows_s=wall,actual_cpu_wall_s=perf_counter()-start,
        matched_uniform_max_epsilon_delta=deltas,bulk_epsilon=samples,
        artifacts={name:digest(folder/name) for name in names},
        straight_reference_receipts={str(w):digest(path/"receipt.json") for w,(path,_) in refs.items()})
    (folder/"receipt.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(key(pol,widths),round(record["actual_cpu_wall_s"],1),"s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--polarization",choices=["TE","TM"],required=True);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    for widths in ((.5,.5),(.46,.46),(.5,.46),(.46,.5)):acquire(a.raw,a.polarization,widths)

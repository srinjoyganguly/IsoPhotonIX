"""Same-domain Meep pulse with independent electric and magnetic launch currents."""
from contextlib import contextmanager
import gzip
import json
import os
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scripts import wire_weak01 as wire
from scripts.wire_weak01 import f,modal
from scripts import mirror_weak01 as mirror


class Branch:
    """Read existing material maps, MPB comparisons and guides without copying them."""
    def __init__(self,r,reference):
        self.base = wire.ROOT/f"r{r}"
        self.reference = reference

    def __truediv__(self,name):
        prior = name=="probes" or name.startswith("phase-") or (name.startswith("THIRD-") and name.endswith(".npz"))
        return (self.reference if prior else self.base)/name


def launch(mp,s,r,a,b,source):
    from measure_open_vector_step_meep import APERTURES,area_file,faithful_stack,verified
    from measure_vector_step_meep import PLANES,FREQ
    from measure_third_meep_step import launch_file
    m = s.m
    folder = s.stage(r)/s.tag(a,b)
    root = s.stage(r)/"probes"
    ref = {str(w):m.sha(launch_file(root,w,r,6.,True)) for w in (a,b)}
    q = source[a]
    config = dict(mesh=r,span_um=6.,widths_nm=[a,b],source_identities=ref,
        actual_source_band=None,source_role="Equivalent electric and magnetic sheet currents",
        reference_role="source_identities is the legacy MPB file for field and receiver comparisons only",
        actual_source_sha256=q[3],plan=wire.PLAN,source_aperture_um=5.,positions_um=PLANES,
        source_x_um=[wire.X,wire.X-.5/r],wavelength_um=1/FREQ,frequency=FREQ,
        meep=mp.__version__,numpy=np.__version__,mirror_signs=[1,1],receiver_band=1,
        sources={str(t):m.sha(t) for t in ("scripts/measure_open_vector_step_meep.py",
                                           "scripts/sheet_weak01.py","scripts/wire_weak01.py")})
    if any(not p.name.startswith("face-") for p in folder.glob("*.npz")):
        raise ValueError("Inspect partial acquisition before restart")
    origin = s.stage(r)/s.tag(a,a)
    if a!=b:
        verified(origin)
    sim,observe = wire.setup(mp,r,q[0],(a,b))
    monitors,data = {},{}
    cs = [mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    keys = ("fields","native_alpha","native_scattered_alpha","native_k_cycles_per_um",
            "native_net_flux","native_scattered_input_flux","incident_flux_E","incident_flux_H")
    for ap in APERTURES:
        size = mp.Vector3(0,ap,ap)
        df = [sim.add_dft_fields(cs,[FREQ],center=mp.Vector3(x),size=size) for x in PLANES]
        flux = [sim.add_flux(FREQ,0,1,mp.FluxRegion(center=mp.Vector3(x),size=size,direction=mp.X))
                for x in (PLANES[0],PLANES[-1])]
        monitors[ap] = df,flux
        data[ap] = {k:[] for k in keys}

    def coefficients(mon):
        sol = sim.get_eigenmode_coefficients(mon,[1],eig_parity=mp.EVEN_Y+mp.EVEN_Z,
                                              eig_resolution=2*r,eig_tolerance=1e-10)
        return sol.alpha[0,0].copy(),float(sol.kpoints[0].x)

    clock = perf_counter()
    times,history,deltas = [],[],[]
    try:
        report,check = observe()
        if report!=q[2]:
            raise ValueError("Source readback")
        for x,y in zip(check,q[1],strict=True):
            np.testing.assert_array_equal(x,y)
        eps,X,Y,Z,bulk = faithful_stack(sim)
        if a!=b:
            for i,x in enumerate(X):
                w = a if x<0 else b
                with np.load(s.stage(r)/s.tag(w,w)/"epsilon.npz") as ref_eps:
                    d = abs(eps[i]-ref_eps["epsilon"][i])
                    deltas.append(float((d[abs(Y)<=.14] if x==0 else d).max()))
            if max(deltas)>1e-6:
                raise ValueError("Terminal masks")
        for i,window in enumerate((dict(until_after_sources=35),dict(until=30))):
            sim.run(**window)
            times.append(sim.meep_time())
            history.append(perf_counter()-clock)
            for ap,(df,flux) in monitors.items():
                row = data[ap]
                row["fields"].append([[sim.get_dft_array(d,c,0).squeeze() for c in cs] for d in df])
                selected = list(map(coefficients,flux))
                row["native_alpha"].append([v[0] for v in selected])
                row["native_k_cycles_per_um"].append([v[1] for v in selected])
                row["native_net_flux"].append([mp.get_fluxes(d)[0] for d in flux])
                inc = sim.get_flux_data(flux[0])
                row["incident_flux_E"].append(inc.E.copy())
                row["incident_flux_H"].append(inc.H.copy())
                if a!=b:
                    with np.load(origin/area_file(ap)) as old:
                        diff = type(inc)(inc.E-old["incident_flux_E"][i],inc.H-old["incident_flux_H"][i])
                    sim.load_flux_data(flux[0],diff)
                    row["native_scattered_alpha"].append(coefficients(flux[0])[0])
                    row["native_scattered_input_flux"].append(mp.get_fluxes(flux[0])[0])
                    sim.load_flux_data(flux[0],inc)
        steps = sim.timestep()
        with (folder/"epsilon.npz").open("xb") as stream:
            np.savez_compressed(stream,epsilon=eps,x=X,y=Y,z=Z)
        for ap,(df,_) in monitors.items():
            grids = [sim.get_array_metadata(dft_cell=d)[1:] for d in df]
            y,z,w = grids[0]
            if abs(w.sum()-ap**2)>1e-12:
                raise ValueError("Aperture")
            for other in grids[1:]:
                for x0,x1 in zip(other,grids[0],strict=True):
                    np.testing.assert_array_equal(x0,x1)
            with (folder/area_file(ap)).open("xb") as stream:
                np.savez_compressed(stream,**data[ap],y=y,z=z,weights=w,x_um=PLANES,times_um_c=times)
    finally:
        sim.reset_meep()
    receipt = dict(configuration=config,actual_backend="Meep native CPU",actual_steps=steps,
        actual_cpu_wall_s=perf_counter()-clock,elapsed_at_windows_s=history,full_grid_cells=[6*r]*3,
        matched_uniform_max_epsilon_delta=deltas,physical_meep_time_um_c=times,bulk_epsilon=bulk,
        cpu_affinity=sorted(os.sched_getaffinity(0)),artifacts={v.name:m.sha(v) for v in folder.glob("*.npz")})
    m.save(folder/"receipt.json",receipt)

def profiles(s,r,rows):
    return {w:modal.profile(s,r,w,rows[r,w]["large"]) for w in s.W}


def straight(s,r,w,rows,bases):
    data,ids = modal.samples(s,r,w,w,bases)
    return modal.straight(s,r,w,data,rows[r,w],ids)


def prepare(mp,s,material,new):
    # The complete native launch is a separate, immutable control.
    m = s.m
    cfg = wire.protocol(s)
    rows = {(v["mesh"],v["width"]):v for v in cfg["rows"]}
    paths = [m.DOC/(k+"-weak01.json.gz") for k in ("flux","modal","mirror")]
    control,projection,quadrature = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
    if (not projection["original"]==quadrature["source"]==m.sha(paths[0]) or
        control["worker"]!=m.sha(f.__file__) or projection["worker"]!=m.sha(modal.__file__)
        or quadrature["worker"]!=m.sha(mirror.__file__)):
        raise ValueError("MPB control")
    sources = {(r,w):wire.static(mp,s,v,False) for (r,w),v in rows.items()}
    key = dict(plan=wire.PLAN,launcher=m.sha(__file__),parent=s.key(),baseline=list(map(m.sha,paths)),
               currents=[v[3] for v in sources.values()])
    paths = {r:Branch(r,s.stage(r)) for r in s.R}
    for r in s.R:
        for w in s.W:
            s.purity(r,w)
        marker = paths[r]/"admit.json"
        admit = dict(key=key,eligible_bilateral_settings=[dict(mesh=r,span_um=6.)])
        if new and not marker.exists():
            for a,b in s.PAIRS:
                i = s.R.index(r)*len(s.PAIRS)+s.PAIRS.index((a,b))
                old,scores = f.drive(mp,s,material,r,a,b,"verify")
                if old!=control["box"][i] or scores!=control["samples"][2*i:2*i+2]:
                    raise ValueError("Baseline fields")
            m.save(marker,admit)
        if m.read(marker)!=admit:
            raise ValueError("Control identity")
    return rows,sources,key,paths


@contextmanager
def branch(mp,s,ready):
    import measure_third_meep_step as legacy
    rows,sources,key,paths = ready

    def acquire(root,probes,widths,*,mesh,refined):
        if not refined or root!=paths[mesh] or probes!=root/"probes":
            raise ValueError("Stage identity")
        launch(mp,s,mesh,*widths,{w:sources[mesh,w] for w in s.W})

    def purity(r,w):
        from analyze_third_meep_straight import analyze
        m,root = s.m,paths[r]
        report = analyze(root,root/"probes",m.EME,s.z.REF,w,refined=True)
        report["mpb_reference_sha256"] = report["physical_source_sha256"]
        report["physical_source_sha256"] = sources[r,w][3]
        report["launch"] = "Electric and magnetic sheets. MPB serves as the reference receiver."
        marker = root/f"vector-eme-third-meep-straight-{w}-r{r}.json"
        if not marker.exists():
            m.save(marker,report)
        if m.read(marker)!=report or not report["physical_purity_gate"]:
            raise ValueError("Sheet source purity")
        return m.sha(marker)

    with (patch.multiple(s,stage=paths.__getitem__,key=lambda:key,purity=purity),
          patch.object(legacy,"acquire",acquire)):
        yield rows


def drive(mp,s,material,rows,mode,r,a,b):
    if r not in s.R or (a,b) not in s.PAIRS or mode not in ("new","resume","verify"):
        raise ValueError("Unregistered drive")
    basis = profiles(s,r,rows)
    m = s.m
    if a!=b:
        for w in s.W:
            s.purity(r,w)
            if not straight(s,r,w,rows,basis)["passed"]:
                raise ValueError("Discrete projection purity")
    old,scores = f.drive(mp,s,material,r,a,b,mode)
    folder = s.stage(r)/s.tag(a,b)
    config = m.read(folder/"receipt.json")["configuration"]
    marker = s.stage(r)/f"currents-{a}.json"
    if (config["actual_source_sha256"]!=m.sha(marker) or config["actual_source_band"] is not None
        or config["plan"]!=wire.PLAN or config["widths_nm"]!=[a,b] or config["mesh"]!=r):
        raise ValueError("Current identity")
    correction = mirror.measure(folder,r)
    modal_test = straight(s,r,a,rows,basis) if a==b else None
    return old,scores,correction,modal_test


if __name__=="__main__":
    cmd,*args = sys.argv[1:]
    with f.model.session() as (mp,s,material,_):
        ready = prepare(mp,s,material,cmd=="controls")
        if cmd=="controls":
            print(ready[2]["currents"])
        else:
            with branch(mp,s,ready) as rows:
                print(drive(mp,s,material,rows,cmd,*map(int,args)))

"""Compare the preregistered two guided 3D step channels using measured and EME port fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from backend.vector_eme import vector_network


def pair(z):
    return [float(np.real(z)), float(np.imag(z))]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def port_mode(reference, polarization, span):
    y, z, weights = reference["y"], reference["z"], reference["weights"]
    if weights.shape != (len(y), len(z)) or not np.isclose(weights.sum(), span**2, rtol=1e-8):
        raise ValueError("Invalid physical port quadrature.")
    native = reference["fields"][-1, -1].copy()
    ey, ez, hy, hz = native
    flux = .5*np.sum(weights*(ey*hz.conj()-ez*hy.conj())).real
    component = ey if polarization == "TE" else ez
    center = (abs(y[:, None]) <= .1) & (abs(z[None, :]) <= .06)
    anchor = np.sum(weights[center]*component[center])
    if flux <= 0 or abs(anchor) <= 1e-8*np.max(abs(component))*weights[center].sum():
        raise ValueError("The straight output cannot define a positive-power central-field port gauge.")
    return native*np.exp(-1j*np.angle(anchor))/np.sqrt(flux)


def project(fields, mode, weights):
    ey, ez, hy, hz = np.moveaxis(fields, -3, 0)
    ey0, ez0, hy0, hz0 = mode
    e = np.sum(weights*(ey*hz0.conj()-ez*hy0.conj()), axis=(-2, -1))
    h = np.sum(weights*(ey0.conj()*hz-ez0.conj()*hy), axis=(-2, -1))
    return np.stack(((e+h)/4, (e-h)/4), axis=-1)


def field_power(fields, weights):
    ey, ez, hy, hz = np.moveaxis(fields, -3, 0)
    return .5*np.sum(weights*(ey*hz.conj()-ez*hy.conj()).real,axis=(-2,-1))


def observations(raw, mesh, span, polarization, stage_reader=None, *, port_basis=None):
    def load_stage(widths):
        key = f"r{mesh}-w{span}-{polarization}-" + "-".join(str(v) for v in widths)
        folder = raw / key
        receipt = json.loads((folder / "receipt.json").read_bytes())
        if checksum(folder / "fields.npz") != receipt["archive_sha256"]:
            raise ValueError("Native archive digest differs from the measured receipt.")
        with np.load(folder / "fields.npz", allow_pickle=False) as data:
            return {k: data[k] for k in ("fields", "weights", "y", "z", "native_alpha", "native_scattered_alpha",
                                          "mpb_k_cycles_per_um", "port_x_um")}, receipt
    if stage_reader is not None:
        load_stage = stage_reader
    refs, modes, controls, betas = {}, {}, [], {}
    for width in (500,460):
        r, rec = load_stage((width, width))
        refs[width] = r
        modes[width] = port_mode(r, polarization, span) if port_basis is None else port_basis(r,width)
        a = project(r["fields"], modes[width], r["weights"])
        # Both increments are positive, 0.25 um; the guided beta*dx is below pi.
        local = np.angle(a[-1, [1,3],0]/a[-1, [0,2],0])/.25
        if np.any(local <= 0) or np.any(local * .25 > np.pi-.05):
            raise ValueError("Measured phase increment is ambiguous.")
        betas[width] = float(np.mean(local))
        straight = a[:, -1, 0]/a[:, 0, 0]
        controls.append(dict(width_nm=width, beta_measured_per_um=betas[width],
            n_eff_meep=betas[width]*1.55/(2*np.pi), n_eff_mpb=(r["mpb_k_cycles_per_um"][-1]*1.55).tolist(),
            two_beta_estimates_per_um=local.tolist(), straight_T=float(abs(straight[-1])**2),
            forward_late_delta=float(abs(straight[-1]-straight[0])), backward_fraction_amplitude=float(abs(a[-1,0,1]/a[-1,0,0])),
            poynting_vs_native_straight_T_error=float(abs(abs(straight[-1])**2-abs(r["native_alpha"][-1,-1,0]/r["native_alpha"][-1,0,0])**2)),
            source_sha256=rec["configuration"]["source_sha256"], archive_sha256=rec["archive_sha256"],
            cpu_wall_s=rec["cpu_wall_s"], material_samples=rec["epsilon_probe"], actual_steps=rec["actual_steps"],
            full_grid_cells=rec["mesh_cells"]))
    rows=[]
    for widths in ((500,460),(460,500)):
        d, rec = load_stage(widths)
        src, dst = widths
        r = refs[src]
        a = project(r["fields"], modes[src], r["weights"])
        b = project(d["fields"], modes[src], r["weights"])
        c = project(d["fields"], modes[dst], r["weights"])
        corrected = project(d["fields"] - r["fields"], modes[src], r["weights"])
        straight_flux=field_power(r["fields"],r["weights"])
        device_flux=field_power(d["fields"],r["weights"])
        scattered_flux=field_power(d["fields"]-r["fields"],r["weights"])
        measured=[]
        for i, j in ((0,3),(1,2)):
            L=abs(r["port_x_um"][i])
            inc=a[:,i,0]
            rr=corrected[:,i,1]/inc
            tt=c[:,j,0]/inc
            tr=a[:,j,0]/inc
            loc_t=tt*np.exp(-1j*L*(betas[src]+betas[dst]))
            loc_r=rr*np.exp(-2j*L*betas[src])
            measured.append(dict(plane_um=float(L),r=pair(rr[-1]),t=pair(tt[-1]),
                through_reference=pair(tr[-1]),through_normalized_t=pair(tt[-1]/tr[-1]),
                R=float(abs(rr[-1])**2),T=float(abs(tt[-1])**2),
                net_axial_transmission=float(device_flux[-1,j]/straight_flux[-1,i]),
                scattered_backward_net_flux=float(-scattered_flux[-1,i]/straight_flux[-1,i]),
                net_straight_axial_through=float(straight_flux[-1,j]/straight_flux[-1,i]),t_local=pair(loc_t[-1]),r_local=pair(loc_r[-1]),
                drift_t=float(abs(tt[-1]-tt[0])),drift_r=float(abs(rr[-1]-rr[0])),
                raw_backwards_ratio=pair(b[-1,i,1]/inc[-1]),incident_through_change=pair(b[-1,i,0]/inc[-1]-1)))
        native_in = r["native_alpha"][-1,0,0]
        mpb_device = d["mpb_k_cycles_per_um"][-1]*1.55
        mpb_reference = np.array([refs[src]["mpb_k_cycles_per_um"][-1,0],refs[dst]["mpb_k_cycles_per_um"][-1,1]])*1.55
        mr = abs(d["native_scattered_alpha"][-1,1]/native_in)
        mt = abs(d["native_alpha"][-1,-1,0]/native_in)
        a0,a1=measured
        delta_r=abs(complex(*a0["r_local"])-complex(*a1["r_local"]))
        delta_t=abs(complex(*a0["t_local"])-complex(*a1["t_local"]))
        independent_r=abs(mr-np.sqrt(a0["R"]))
        rows.append(dict(widths_nm=widths, planes=measured, native_MPB_R=float(mr**2),native_MPB_T=float(mt**2),
             weak_r_repeatability_floor=float(max(a0["drift_r"],a1["drift_r"],delta_r,independent_r)),
             independent_modulus_r_delta=float(independent_r),independent_modulus_t_delta=float(abs(mt-np.sqrt(a0["T"]))),
             local_r_plane_change=float(delta_r),local_t_plane_change=float(delta_t),
             MPB_device_terminal_neff=mpb_device.tolist(),MPB_uniform_terminal_neff=mpb_reference.tolist(),
             MPB_terminal_neff_delta=(mpb_device-mpb_reference).tolist(),
             material_samples=rec["epsilon_probe"],cpu_wall_s=rec["cpu_wall_s"],
             archive_sha256=rec["archive_sha256"],actual_steps=rec["actual_steps"],full_grid_cells=rec["mesh_cells"]))
    # Reciprocity makes the two off-diagonal entries equal in a common port gauge.
    # For true orthonormal power modes a passive restricted S must also be contractive.
    bilateral=[]
    for index in range(2):
        a,b=[row["planes"][index] for row in rows]
        for gauge,rkey,tkey in (("matched ports","r","t"),("junction","r_local","t_local")):
            matrix=np.array([[complex(*a[rkey]),complex(*b[tkey])],[complex(*a[tkey]),complex(*b[rkey])]])
            bilateral.append(dict(plane_um=a["plane_um"],gauge=gauge,
                 complex_reciprocity_error=float(abs(matrix[0,1]-matrix[1,0])),
                 singular_values=np.linalg.svd(matrix,compute_uv=False).tolist(),
                 max_incident_coherent_output_power=float(np.linalg.norm(matrix,2)**2)))
    return dict(mesh=mesh,span_um=span,polarization=polarization,straight=controls,step=rows,bilateral=bilateral)


def measured_bases(root, mesh):
    bases=[]
    for w in (.5,.46):
        folder=root/f"r{mesh}-w{w}-m64"
        receipt=json.loads((folder/"receipt.json").read_bytes())
        if checksum(folder/"fields.npz")!=receipt["array_sha256"]:
            raise ValueError("Prior EME native basis archive digest differs.")
        p=receipt["inputs"]["params"]
        if p["wavelength_um"]!=1.55 or p["pml_um"] or p["span_um"]!=[3.,3.] or p["mode_count"]!=64:
            raise ValueError("The referenced EME basis uses different physical parameters.")
        group=[]
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            for i,(e,h,b) in enumerate(zip(data["E"],data["H"],data["beta"])):
                if i in (0,1):
                    n=e.shape[1]; y=(np.arange(n)-n/2+(i==0)/2)/mesh
                    z=(np.arange(n)-n/2+(i==1)/2)/mesh
                    center=(abs(y[:,None])<=.1)&(abs(z[None,:])<=.06)
                    anchor=e[i+1][center].sum()
                    if abs(anchor)<1e-8:raise ValueError("Unresolved EME polarization gauge.")
                    gauge=np.exp(-1j*np.angle(anchor));e=e*gauge;h=h*gauge
                group.append(dict(E=e,H=h,beta=b,n_eff=b*1.55/(2*np.pi),dA=1/mesh**2))
        bases.append(group)
    return bases


def simulated(root, mesh):
    bases=measured_bases(root,mesh)
    out={}
    for L in (0.,1.,1.25):
        net=vector_network(bases,[L,L]);S=net["S"];k=len(bases[0])
        for i,pol in enumerate(("TE","TM")):
            for rev in (0,1):
                a=i+rev*k;b=i+(1-rev)*k
                out[(pol,rev,L)]=dict(t=pair(S[b,a]),r=pair(S[a,a]),
                    interface_continuity=float(net["interface_residuals"][0,a]),
                    effective_indices=[float(g[i]["n_eff"].real) for g in bases])
    return out


def compare(measurements, basis):
    by_case={(m["mesh"],m["span_um"],m["polarization"]):m for m in measurements}
    rows=[]
    for mesh in (24,32):
        if not any((mesh,3.,pol) in by_case for pol in ("TE","TM")): continue
        prediction=simulated(basis,mesh)
        for pol in ("TE","TM"):
            if (mesh,3.,pol) not in by_case:continue
            m=by_case[mesh,3.,pol]
            for rev,step in enumerate(m["step"]):
                plane=step["planes"][0];eme=prediction[pol,rev,1.25];eme0=prediction[pol,rev,0.]
                t,r=complex(*plane["t"]),complex(*plane["r"]);t0,r0=complex(*plane["t_local"]),complex(*plane["r_local"])
                et,er=complex(*eme["t"]),complex(*eme["r"]);et0,er0=complex(*eme0["t"]),complex(*eme0["r"])
                def sensitivities(other):
                    alt=other["step"][rev]["planes"][0]
                    return dict(complex_t=float(abs(t-complex(*alt["t"]))),complex_r=float(abs(r-complex(*alt["r"]))),
                                junction_t=float(abs(t0-complex(*alt["t_local"]))),junction_r=float(abs(r0-complex(*alt["r_local"]))))
                mesh_change=sensitivities(by_case[56-mesh,3.,pol]) if (56-mesh,3.,pol) in by_case else None
                window_change=sensitivities(by_case[24,4.5,pol]) if mesh==24 and (24,4.5,pol) in by_case else None
                measured_window_delta=None
                if (24,4.5,pol) in by_case and (24,3.,pol) in by_case:
                    window24=by_case[24,4.5,pol]["step"][rev]["planes"][0];small24=by_case[24,3.,pol]["step"][rev]["planes"][0]
                    measured_window_delta=abs(complex(*window24["t"])-complex(*small24["t"]))
                p_error=abs(abs(et)**2-abs(t)**2);phase_err=abs(np.angle(t/et))
                r_error=abs(r-er);r_relative=abs(abs(r)-abs(er))/max(abs(r),1e-15)
                floor=step["weak_r_repeatability_floor"]
                gates=dict(straight=all(abs(v["straight_T"]-1)<=.02 and v["backward_fraction_amplitude"]<=.02 for v in m["straight"]),
                     late=max(plane["drift_t"],plane["drift_r"])<=.005,mesh_and_window=(mesh_change["complex_t"]<=.03 and measured_window_delta<=.03) if mesh_change is not None and measured_window_delta is not None else None,
                     through_power=p_error<=.02,through_phase=phase_err<=.08,reflect_resolved=abs(r)>3*floor,
                     reflect_complex=r_error<=.01,reflect_relative=r_relative<=.25)
                rows.append(dict(mesh=mesh,polarization=pol,widths_nm=step["widths_nm"],EME_neff=eme["effective_indices"],
                     measured_plane_t=pair(t),EME_plane_t=pair(et),measured_plane_r=pair(r),EME_plane_r=pair(er),
                     measured_junction_t=pair(t0),EME_junction_t=pair(et0),measured_junction_r=pair(r0),EME_junction_r=pair(er0),
                     through_power_absolute_delta=float(p_error),through_phase_rad=float(phase_err),
                     junction_phase_rad=float(abs(np.angle(t0/et0))),reflection_complex_delta=float(r_error),
                     reflection_junction_complex_delta=float(abs(r0-er0)),reflection_relative_magnitude_delta=float(r_relative),
                     uncertainty_floor=floor,mesh_change=mesh_change,window_change=window_change,
                     eme_interface_continuity=eme["interface_continuity"],gates={k:bool(v) if v is not None else None for k,v in gates.items()}))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("basis",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--partial",action="store_true",help="Publish only complete four-stage bilateral groups.")
    p.add_argument("--material-description",default="Original native prism step and rectangular Block references. Terminal material-equivalence check failed on the 460 nm lead.")
    args=p.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=[];pending=[]
    for r,s in ((24,3.),(32,3.),(24,4.5)):
        for pol in ("TE","TM"):
            complete=all((args.raw/f"r{r}-w{s}-{pol}-{a}-{b}"/"receipt.json").is_file() for a,b in ((500,500),(460,460),(500,460),(460,500)))
            if not complete and args.partial:
                pending.append(dict(mesh=r,span_um=s,polarization=pol));continue
            rows.append(observations(args.raw,r,s,pol))
    if not rows:raise ValueError("No complete four-stage bilateral experiment is available.")
    receipt=dict(protocol_sha256=checksum(Path("docs/verification/vector-eme-meep-step-protocol.json")),
                 native=rows,comparison=compare(rows,args.basis),pending_groups=pending,material_representation=args.material_description,excluded_port="Third near-light-line channel; unresolved junction continuity and open-boundary dependence.")
    args.output.write_text(json.dumps(receipt,separators=(",",":"),allow_nan=False)+"\n")

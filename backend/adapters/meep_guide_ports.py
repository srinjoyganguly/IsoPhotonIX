"""Native configurable Meep sources, boundary layers and signed finite-height modal readout."""
import numpy as np


def setup(mp, cfg):
    ex=cfg["experiment"]
    dom=cfg["geometry"]["domain"]
    pml=cfg["pml_um"]; f=1/cfg["wavelength_um"]
    size=mp.Vector3(0,dom["y"]-(2*pml if ex["y_boundary"]=="pml" else 0),
                      dom["z"]-(2*pml if ex["z_boundary"]=="pml" else 0))
    layers=[mp.PML(pml,direction=mp.X)]
    for axis,value in ((mp.Y,ex["y_boundary"]),(mp.Z,ex["z_boundary"])):
        if value=="pml":
            layers.append(mp.PML(pml,direction=axis))
    sources=[]
    for s in ex["sources"]:
        temporal=mp.GaussianSource(f, fwidth=.6*f,cutoff=4)
        center=mp.Vector3(s["x_um"],s["y_um"],s["z_um"])
        if s["kind"]=="electric-dipole":
            sources.append(mp.Source(temporal,component=getattr(mp,s["component"]),amplitude=s["amplitude"],center=center))
        else:
            sources.append(mp.EigenModeSource(temporal,amplitude=s["amplitude"],center=center,size=size,
                direction=mp.X,eig_band=s["band"],eig_kpoint=mp.Vector3(s["direction"]*f*2),
                eig_match_freq=True,eig_parity=mp.NO_PARITY,eig_resolution=cfg["resolution"],eig_tolerance=1e-11))
    return sources,layers,size


def detectors(mp,sim,cfg,size):
    result=[]
    f=1/cfg["wavelength_um"]
    for x in cfg["experiment"]["monitor_x_um"]:
        center=mp.Vector3(x)
        volume=mp.Volume(center=center,size=size)
        mode=sim.add_mode_monitor(f,0,1,mp.ModeRegion(center=center,size=size,direction=mp.X),yee_grid=True)
        field=sim.add_dft_fields([mp.Ey,mp.Ez,mp.Hy,mp.Hz],f,0,1,where=volume,yee_grid=False)
        result.append((x,volume,mode,field))
    return result


def readout(mp,sim,cfg,monitors):
    f=1/cfg["wavelength_um"]
    bands=cfg["experiment"]["bands"];res=cfg["resolution"]
    objects=cfg["geometry"]["objects"]
    core=next(o for o in objects if o["id"]=="core")
    clad=max([cfg["cladding_index"]]+[o["refractive_index"] for o in objects if o["id"]=="substrate"])
    source_n=(core["refractive_index"]+clad)/2
    fields=[];amplitudes=[];report=[]
    for x,volume,monitor,field in monitors:
        yz=np.asarray([sim.get_dft_array(field,comp,0) for comp in (mp.Ey,mp.Ez,mp.Hy,mp.Hz)])
        _,y,z,w=sim.get_array_metadata(dft_cell=field)
        if yz.shape!=(4,len(y),len(z)) or np.shape(w)!=yz.shape[1:]:
            raise ValueError("Stored tangential DFT samples do not align with the Meep area weights.")
        fields.append(yz)
        direct=float(np.sum(w*(yz[0]*yz[3].conj()-yz[1]*yz[2].conj()).real))
        native_flux=float(mp.get_fluxes(monitor)[0])
        coefficients=np.zeros((len(bands),2),complex)
        rows=[]
        for j,band in enumerate(bands):
            branches=[]
            for branch,sign in enumerate((1,-1)):
                mp.set_random_seed(0)
                val=sim.get_eigenmode_coefficients(monitor,[band],eig_parity=mp.NO_PARITY,eig_resolution=res,
                    eig_tolerance=1e-11,direction=mp.X,kpoint_func=lambda freq,index:mp.Vector3(sign*freq*source_n))
                k=val.kpoints[0];n=k.x/f;vg=float(np.asarray(val.vgrp).flat[0])
                if n*sign<=clad or vg*sign<=0:
                    raise ValueError(f"Band {band} lacks a guided mode with the requested propagation sign at X={x}.")
                mp.set_random_seed(0)
                mode=sim.get_eigenmode(f,mp.X,volume,band,k,parity=mp.NO_PARITY,resolution=res,eigensolver_tol=1e-11)
                offsets=[(0.,0.),(.25,0.),(0.,.25),(.25,.25),(-.25,.25)]
                pts=[mp.Vector3(x,dy*core["size"]["y"],dz*core["size"]["z"]) for dy,dz in offsets]
                anchors=np.asarray([mode.amplitude(pt,c) for pt in pts for c in (mp.Ey,mp.Ez,mp.Ex)])
                if not np.isfinite(anchors).all() or max(abs(anchors))<1e-12:
                    raise ValueError("Missing electric phase anchor for an observed mode.")
                ai=int(np.flatnonzero(abs(anchors)>=.45*max(abs(anchors)))[0])
                amplitude=val.alpha[0,0,branch]*(anchors[ai]/abs(anchors[ai]))*np.sign(vg)
                coefficients[j,branch]=amplitude
                branches.append(dict(sign=sign,neff=float(n),group_velocity=vg,anchor_index=ai,
                    real=float(amplitude.real),imag=float(amplitude.imag),power=float(abs(amplitude)**2)))
            rows.append(dict(band=band,branches=branches))
        if not np.isfinite(coefficients).all() or not np.isfinite(yz).all():
            raise ValueError("Nonfinite native mode or field.")
        ambiguities=[(a["band"],b["band"]) for i,a in enumerate(rows) for b in rows[i+1:]
                     if abs(a["branches"][0]["neff"]-b["branches"][0]["neff"])<1e-4]
        for row in rows:
            row["distinct_within_requested_bands"]=not any(row["band"] in pair for pair in ambiguities)
        amplitudes.append(coefficients)
        report.append(dict(x_um=x,total_flux=native_flux,collocated_field_flux=direct,
            selected_signed_modal_flux=float(np.sum(abs(coefficients[:,0])**2-abs(coefficients[:,1])**2)),modes=rows))
    return dict(monitor_x_um=np.array(cfg["experiment"]["monitor_x_um"]),modal_bands=np.array(bands),modal_amplitudes=np.array(amplitudes),
        monitor_EH=np.stack(fields),monitor_y_um=np.array(y),monitor_z_um=np.array(z),monitor_quadrature=np.array(w)),dict(
        monitor_ports=report,modal_convention="Rows follow requested MPB bands, columns +X and -X. Squared amplitude is native modal power. Gauge is the first transverse field sample exceeding 45% of maximum among five interior positions and Ey/Ez/Ex. Raw complex amplitudes depend on incident drive and observation duration.",
        field_monitor_components=["Ey","Ez","Hy","Hz"],field_monitor_axes=["port","component","y","z"],
        boundary_axes={"x":"pml","y":cfg["experiment"]["y_boundary"],"z":cfg["experiment"]["z_boundary"]})


class GuidePointSampler:
    """Measure a native signed time history and a separate complex DFT at each point."""

    component_names=("Ex","Ey","Ez","Hx","Hy","Hz")
    c_um_per_fs=.299792458

    def __init__(self,mp,sim,cfg):
        self.sim=sim
        self.frequency=1/cfg["wavelength_um"]
        self.components=[getattr(mp,name) for name in self.component_names]
        self.coords=np.asarray([[p[k] for k in ("x_um","y_um","z_um")]
                                for p in cfg["experiment"]["field_probes_um"]])
        self.points=[mp.Vector3(*p) for p in self.coords]
        self.detectors=[sim.add_dft_fields(self.components,self.frequency,0,1,
            where=mp.Volume(center=p,size=mp.Vector3()),yee_grid=True,decimation_factor=1) for p in self.points]
        self.steps=[]
        self.samples=[]

    def sample(self,sim):
        step=sim.timestep()
        if self.steps and step==self.steps[-1]:
            return
        self.steps.append(step)
        self.samples.append([[sim.get_field_point(c,p) for c in self.components] for p in self.points])

    def finish(self):
        dt=self.sim.fields.dt
        step=np.asarray(self.steps)
        if not np.array_equal(step,np.arange(self.sim.timestep()+1)):
            raise ValueError("Point field history omitted a native time step.")
        t=step*dt
        fields=np.asarray(self.samples,dtype=np.complex128)
        native=np.asarray([[np.asarray(self.sim.get_dft_array(m,c,0)).item() for c in self.components] for m in self.detectors])
        # DFT monitors update at the end of each step. E and H use different
        # physical clocks; the unused all-zero initial state contributes no field.
        clocks=np.stack((t,t-dt/2),axis=1)
        phase=np.exp(2j*np.pi*self.frequency*clocks[1:])
        offline=np.zeros_like(native)
        for group in (0,1):
            slot=slice(3*group,3*group+3)
            offline[:,slot]=np.einsum("t,tpc->pc",phase[:,group],fields[1:,:,slot])*dt/np.sqrt(2*np.pi)
        common=fields[:-1].copy()
        common[:,:,3:]=(fields[:-1,:,3:]+fields[1:,:,3:])/2
        if not all(np.isfinite(a).all() for a in (clocks,fields,native,offline,common)):
            raise ValueError("Nonfinite measured point fields.")
        rows=[]
        bins=np.array_split(np.arange(len(common)),min(len(common),240))
        preview=np.asarray([[np.min(common[b].real,axis=0),np.max(common[b].real,axis=0)] for b in bins])
        for i,p in enumerate(self.coords):
            norm=np.linalg.norm(native[i])
            mask=(np.abs(native[i])>0)&(np.abs(native[i])>.01*np.max(np.abs(native[i])))
            err=float(np.linalg.norm(native[i]-offline[i])/norm) if norm>0 else None
            phases=abs(np.angle(offline[i,mask]*native[i,mask].conj()))
            max_phase=float(max(phases)) if np.any(mask) else None
            rows.append(dict(position_um=p.tolist(),preview_min=preview[:,0,i,:].T.tolist(),
                preview_max=preview[:,1,i,:].T.tolist(),native_frequency_real=native[i].real.tolist(),
                native_frequency_imag=native[i].imag.tolist(),peak_magnitude=np.max(abs(common[:,i]),axis=0).tolist(),
                dft_vector_relative_residual=err,dft_max_resolved_phase_residual_rad=max_phase,
                dft_check_qualified=bool(err is not None and err<=.01 and max_phase is not None and max_phase<=.05)))
        arrays=dict(probe_xyz_um=self.coords,probe_e_time_fs=clocks[:,0]/self.c_um_per_fs,
            probe_h_time_fs=clocks[:,1]/self.c_um_per_fs,probe_signed_native_fields=fields,
            probe_synchronized_time_fs=t[:-1]/self.c_um_per_fs,probe_synchronized_fields=common,
            probe_native_dft=native,probe_offline_dft=offline)
        metadata=dict(point_probes=rows,point_probe_preview_bounds_fs=[[float(t[b[0]]/self.c_um_per_fs),
            float(t[b[-1]]/self.c_um_per_fs)] for b in bins],point_probe_components=list(self.component_names),point_probe_samples=len(t),
            point_probe_synchronized_samples=len(t)-1,point_probe_frequency_per_um=self.frequency,
            point_probe_convention="Native traces have axes [time,point,Ex/Ey/Ez/Hx/Hy/Hz], with H lagging E by half a step. Synchronized H is the arithmetic mean of adjacent native half-time samples at each E time; the unsupported final common time is omitted. Native and independently integrated complex phasors use positive exponential with dt/sqrt(2*pi).")
        return arrays,metadata

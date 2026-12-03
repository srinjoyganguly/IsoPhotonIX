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

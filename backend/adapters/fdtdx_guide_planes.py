"""Signed single-frequency modal receive planes for a finite-height straight guide."""
from __future__ import annotations

from importlib.metadata import version

import numpy as np

from .fdtdx_ports3d_adapter import modal_amplitudes, port_basis
from .guide_point_readout import COMPONENTS


def plane_indices(requested, layout):
    nx = layout["shape"][0]
    dx = layout["dx_um"]
    pml = layout["pml_cells"]
    indices = [round(x / dx + nx / 2) for x in requested]
    if len(set(indices)) != len(indices):
        raise ValueError("Use distinct modal receiver planes on the actual grid.")
    if any(i <= pml or i >= nx - pml - 1 for i in indices):
        raise ValueError("Move each modal receiver inside the nonabsorbing X domain.")
    if any(abs(i - layout["source_start"][0]) < 2 for i in indices):
        raise ValueError("Leave at least two grid cells between source and modal receivers.")
    return indices


def final_cycle_window(config, steps, dt):
    cycles=config.get("sheet_window_cycles")
    if cycles is None:return None
    period=config["wavelength_um"]*1e-6/299792458.
    count=round(cycles*period/dt)
    if count<2 or count>=steps:
        raise ValueError("The requested final optical cycles exceed the actual detector time lattice.")
    return dict(requested_cycles=cycles,first_step=steps-count,stop_step_exclusive=steps,samples=count,
                dt_seconds=float(dt),first_sample_fs=(steps-count)*dt*1e15,last_sample_fs=(steps-1)*dt*1e15,
                interval_fs=count*dt*1e15,actual_cycles=count*dt/period)


def detectors(fdtdx, config, layout, simulation):
    monitors, constraints = [], []
    p = layout["pml_cells"]
    _, ny, nz = layout["shape"]
    indices = plane_indices(config.get("sheet_modal_x_um", []), layout)
    window=final_cycle_window(config,simulation.time_steps_total,simulation.time_step_duration)
    active={}
    if window is not None:
        active["switch"]=fdtdx.OnOffSwitch(fixed_on_time_steps=list(range(window["first_step"],window["stop_step_exclusive"])))
    for j, ix in enumerate(indices):
        detector = fdtdx.PhasorDetector(name=f"sheet_modal_{j}", partial_grid_shape=(1, ny-2*p, nz-2*p),
                      wave_characters=(fdtdx.WaveCharacter(wavelength=config["wavelength_um"]*1e-6),),
                      components=COMPONENTS, exact_interpolation=True, scaling_mode="continuous", plot=False,**active)
        monitors.append(detector)
        constraints.append(detector.set_grid_coordinates(axes=(0,1,2), sides=("-","-","-"), coordinates=(ix,p,p)))
    return monitors, constraints


def prepare_basis(config,layout,arrays,dt,count):
    _,ny,nz=layout["shape"]
    p,dx=layout["pml_cells"],layout["dx_um"]
    x=layout["source_start"][0]
    ep=arrays.inv_permittivities[:,x:x+1,p:ny-p,p:nz-p]
    objects={v["id"]:v for v in config["geometry"]["objects"]}
    clad=max(config["cladding_index"],objects.get("substrate",{}).get("refractive_index",1.))
    f=np.array([1/config["wavelength_um"]])
    bands=[port_basis(ep,f,f*299792458e6,dx,dt,clad,objects["core"]["refractive_index"],mode_index=i) for i in range(count)]
    if count==2:
        ns=[float(mode["mode_neff"][0].real) for mode,_ in bands]
        if ns[0]-ns[1]<.02:
            raise ValueError("The two guided bands are degenerate or unordered at this cross section.")
        for j,(mode,info) in enumerate(bands):
            ey=mode["raw_mode_e"][0,1,0]
            parity=float(np.vdot(ey,ey[::-1]).real/np.vdot(ey,ey).real)
            if (-1)**j*parity<.80 or max(info["edge_electric_l2_fraction"])>.05:
                raise ValueError("The two-band cross section needs confined, field-identified even and odd quasi-TE modes.")
            info.update(signed_y_parity=parity,transverse_Ey_family="even" if j==0 else "odd")
        for j,(mode,info) in enumerate(bands):
            other=bands[1-j][0]
            trial=np.concatenate((mode["mode_e"],mode["mode_h"]),axis=1)
            other_a,_=modal_amplitudes(trial,other["mode_e"],other["mode_h"],dx**2)
            own,_=modal_amplitudes(trial,mode["mode_e"],mode["mode_h"],dx**2)
            overlap=float(abs(other_a[0,0]/own[0,0]))
            if overlap>.10:raise ValueError("The two sampled modes are insufficiently distinct at this resolution.")
            info["other_band_normalized_overlap"]=overlap
    return ep,bands


def readout(config,layout,arrays,dt,prepared=None):
    requested=config.get("sheet_modal_x_um",[])
    if not requested:return {},{}
    indices=plane_indices(requested,layout)
    nx,ny,nz=layout["shape"]
    p,dx=layout["pml_cells"],layout["dx_um"]
    count=config.get("sheet_mode_count",1)
    ep,bands=prepared if prepared is not None else prepare_basis(config,layout,arrays,dt,count)
    bands=bands[:count]
    ec=np.stack([b["mode_e"][0] for b,_ in bands])
    hc=np.stack([b["mode_h"][0] for b,_ in bands])
    ns=np.array([b["mode_neff"][0].real for b,_ in bands])
    detail=bands[0][1].copy() if count==1 else {"bands":[i for _,i in bands],"band_count":count}
    detail.update(mode_solver="Installed FDTDX compute_mode using the local Tidy3D mode solver",
                  tidy3d_version=version("tidy3d"),mode_preparation_device="Local CPU callback",
                  maxwell_time_evolution_device=config["device"])
    fields,coefficients,reports=[],[],[]
    coords=(np.asarray(indices)-nx/2)*dx
    for j, ix in enumerate(indices):
        eps = arrays.inv_permittivities[:,ix:ix+1,p:ny-p,p:nz-p]
        if not np.array_equal(np.asarray(ep),np.asarray(eps)):
            raise ValueError("The guided receiver planes must share the registered straight-guide cross section.")
        state = np.asarray(arrays.detector_states[f"sheet_modal_{j}"]["phasor"])
        if state.shape != (1,1,6,1,ny-2*p,nz-2*p) or not np.isfinite(state).all():
            raise ValueError("Expected finite six-component native receive-plane phasors at the drive wavelength.")
        plane = state[0,0,:,0]
        alphas,norm=modal_amplitudes(np.broadcast_to(plane,(count,*plane.shape)),ec,hc,dx**2)
        flux=.5*dx**2*np.real(np.sum(plane[1]*plane[5].conj()-plane[2]*plane[4].conj()))
        modal_flux=float(np.sum(abs(alphas[:,0])**2-abs(alphas[:,1])**2))
        modes=[]
        for band,values in enumerate(alphas):
            branches=[dict(sign=sign,neff=float(sign*ns[band]),real=float(a.real),imag=float(a.imag),power=float(abs(a)**2))
                      for a,sign in zip(values,(1,-1))]
            modes.append(dict(band=band+1,distinct_within_requested_bands=True,branches=branches))
        reports.append(dict(requested_x_um=requested[j],x_um=float(coords[j]),total_flux=float(flux),
            selected_signed_modal_flux=modal_flux,residual_signed_flux=float(flux-modal_flux),modes=modes))
        fields.append(plane);coefficients.append(alphas)
    data = dict(monitor_x_um=coords,monitor_requested_x_um=np.asarray(requested),
                monitor_plane_y_um=(np.arange(p,ny-p)-ny/2)*dx,
                monitor_plane_z_um=(np.arange(p,nz-p)+.5-nz/2)*dx,
                monitor_plane_area_um2=np.asarray(dx**2),monitor_phasors=np.asarray(fields),
                modal_bands=np.arange(1,count+1),modal_amplitudes=np.asarray(coefficients),
                receiver_mode_e=ec[0] if count==1 else ec,receiver_mode_h=hc[0] if count==1 else hc,receiver_neff=ns[0] if count==1 else ns,
                receiver_basis_power=np.asarray(norm[0]) if count==1 else norm)
    meta = dict(monitor_ports=reports,monitor_plane_sampling="Requested X is snapped to a native Ez plane. Y/Z apertures omit all PML cells; raw complex fields, gauge-fixed reciprocal basis and physical coordinates are exported.",
                modal_convention="FDTDX fundamental quasi-TE amplitudes are projected from six colocated phasors at the drive frequency. Columns are +X and -X in the same Ey-positive electric gauge. Squared amplitude is power in native source units. An S matrix requires an independent calibrated incident reference.",
                modal_basis=detail)
    if count==2:
        meta["modal_convention"]="Two guided quasi-TE bands ordered by measured Ey parity, projected on a common power-normalized +X and -X basis. The signed field gauge and independence checks are recorded per band."
    return data, meta

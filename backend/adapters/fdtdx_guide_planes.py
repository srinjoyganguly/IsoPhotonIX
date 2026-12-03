"""Single-frequency fundamental receive planes for a finite-height straight guide."""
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


def detectors(fdtdx, config, layout):
    monitors, constraints = [], []
    p = layout["pml_cells"]
    _, ny, nz = layout["shape"]
    indices = plane_indices(config.get("sheet_modal_x_um", []), layout)
    for j, ix in enumerate(indices):
        detector = fdtdx.PhasorDetector(name=f"sheet_modal_{j}", partial_grid_shape=(1, ny-2*p, nz-2*p),
                      wave_characters=(fdtdx.WaveCharacter(wavelength=config["wavelength_um"]*1e-6),),
                      components=COMPONENTS, exact_interpolation=True, scaling_mode="continuous", plot=False)
        monitors.append(detector)
        constraints.append(detector.set_grid_coordinates(axes=(0,1,2), sides=("-","-","-"), coordinates=(ix,p,p)))
    return monitors, constraints


def readout(config, layout, arrays, dt):
    requested = config.get("sheet_modal_x_um", [])
    if not requested:
        return {}, {}
    indices = plane_indices(requested, layout)
    nx, ny, nz = layout["shape"]
    p, dx = layout["pml_cells"], layout["dx_um"]
    objects = {r["id"]:r for r in config["geometry"]["objects"]}
    clad = max(config["cladding_index"],objects.get("substrate",{}).get("refractive_index",1.))
    f = np.array([1/config["wavelength_um"]])
    ep = arrays.inv_permittivities[:,indices[0]:indices[0]+1,p:ny-p,p:nz-p]
    basis, detail = port_basis(ep, f, f*299792458e6, dx, dt, clad, objects["core"]["refractive_index"])
    detail.update(mode_solver="Installed FDTDX compute_mode using the local Tidy3D mode solver",
                  tidy3d_version=version("tidy3d"),mode_preparation_device="Local CPU callback",
                  maxwell_time_evolution_device=config["device"])
    ec, hc = basis["mode_e"], basis["mode_h"]
    fields, coefficients, reports = [], [], []
    coords = (np.asarray(indices) - nx/2) * dx
    neff = float(basis["mode_neff"][0].real)
    for j, ix in enumerate(indices):
        eps = arrays.inv_permittivities[:,ix:ix+1,p:ny-p,p:nz-p]
        if not np.array_equal(np.asarray(ep),np.asarray(eps)):
            raise ValueError("The guided receiver planes must share the registered straight-guide cross section.")
        state = np.asarray(arrays.detector_states[f"sheet_modal_{j}"]["phasor"])
        if state.shape != (1,1,6,1,ny-2*p,nz-2*p) or not np.isfinite(state).all():
            raise ValueError("Expected finite six-component native receive-plane phasors at the drive wavelength.")
        plane = state[0,0,:,0]
        alpha, norm = modal_amplitudes(plane[None], ec, hc, dx**2)
        alphas = alpha[0]
        flux = .5*dx**2*np.real(np.sum(plane[1]*plane[5].conj()-plane[2]*plane[4].conj()))
        flux_mode = abs(alphas[0])**2 - abs(alphas[1])**2
        branches = [dict(sign=sign,neff=sign*neff,real=float(a.real),imag=float(a.imag),power=float(abs(a)**2))
                    for a,sign in zip(alphas,(1,-1))]
        reports.append(dict(requested_x_um=requested[j],x_um=float(coords[j]),total_flux=float(flux),
                    selected_signed_modal_flux=float(flux_mode),residual_signed_flux=float(flux-flux_mode),
                    modes=[dict(band=1,distinct_within_requested_bands=True,branches=branches)]))
        fields.append(plane);coefficients.append(alphas)
    data = dict(monitor_x_um=coords,monitor_requested_x_um=np.asarray(requested),
                monitor_plane_y_um=(np.arange(p,ny-p)-ny/2)*dx,
                monitor_plane_z_um=(np.arange(p,nz-p)+.5-nz/2)*dx,
                monitor_plane_area_um2=np.asarray(dx**2),monitor_phasors=np.asarray(fields),
                modal_bands=np.array([1]),modal_amplitudes=np.asarray(coefficients)[:,None,:],
                receiver_mode_e=ec[0],receiver_mode_h=hc[0],receiver_neff=np.asarray(neff),
                receiver_basis_power=np.asarray(norm[0]))
    meta = dict(monitor_ports=reports,monitor_plane_sampling="Requested X is snapped to a native Ez plane. Y/Z apertures omit all PML cells; raw complex fields, gauge-fixed reciprocal basis and physical coordinates are exported.",
                modal_convention="FDTDX fundamental quasi-TE amplitudes are projected from six colocated phasors at the drive frequency. Columns are +X and -X in the same Ey-positive electric gauge. Squared amplitude is power in native source units. An S matrix requires an independent calibrated incident reference.",
                modal_basis=detail)
    return data, meta

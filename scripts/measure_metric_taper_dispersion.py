"""Separate axial Yee dispersion of the finite straight taper from its signed grating measurements."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from scripts.calibrate_finite_grating import settings
from scripts.finite_grating_metric_grid import permittivity_planes
from scripts.measure_finite_metric import sha
from scripts.grating_phase_matching import continuous_te

C=0.299792458  # micrometres per femtosecond


def vertical_beta(z,epsilon,k):
    """Self-adjoint nonuniform finite-volume Ey slab eigenvalue with remote Dirichlet walls."""
    h=np.diff(z); widths=(h[:-1]+h[1:])/2
    diagonal=k*k*epsilon[1:-1]-(1/h[:-1]+1/h[1:])/widths
    off=1/(h[1:-1]*np.sqrt(widths[1:]*widths[:-1]))
    n=len(diagonal)-1
    eig=eigh_tridiagonal(diagonal,off,eigvals_only=True,select="i",select_range=(n,n))[0]
    if eig<=0: raise ValueError("Cannot resolve a guided vertical TE branch")
    return np.sqrt(eig)


def transverse(z,model,k,wall_span=1.45):
    # Interrogate the very same staggered material evaluator used inside the measured device.
    # Both x/y sample points lie well within the unetched core of the broad taper.
    planes=permittivity_planes((np.array([-25.1,-25.,-24.9]),np.array([0.,.05,.10]),z),1)
    eps=np.asarray([1/float(p[0,0]) for p in planes])
    physical=z[:-1];sel=(physical>=-wall_span)&(physical<=model["height"]+wall_span)
    beta=vertical_beta(physical[sel],eps[sel],k)
    return beta/k


def local_beta(width,k,vertical,oxide):
    """Fundamental lateral TM slab for dominant Ey normal to the two taper sidewalls."""
    ratio=(vertical/oxide)**2
    v=.5*k*width*np.sqrt(vertical**2-oxide**2)
    def root(value):
        return value*np.tan(value)-ratio*np.sqrt(max(v*v-value*value,0.))
    u=brentq(root,0,min(v,np.pi/2)-1.e-12)
    return np.sqrt((k*vertical)**2-(2*u/width)**2)


def model_phase(ax,z,dt_fs,tap,wave_nm,axial=True,wall_span=1.45):
    wave=wave_nm/1000
    omega=2*np.pi*C/wave
    k=2*np.sin(omega*dt_fs/2)/(C*dt_fs)
    n=transverse(z,tap,k,wall_span=wall_span)
    left=-tap["taper"]-tap["buffer"]/2
    lo=np.maximum(ax[:-1],left);hi=np.minimum(ax[1:],0.)
    idx=hi>lo
    length=(hi-lo)[idx]
    pitch=np.diff(ax)[idx]
    x=((lo+hi)/2)[idx]
    width=tap["guide_width"]+(tap["width"]-tap["guide_width"])*np.clip((x+tap["taper"])/tap["taper"],0,1)
    transverse_k=np.array([local_beta(w,k,n,tap["n_oxide"]) for w in width])
    normalized=pitch*transverse_k/2
    if np.max(normalized)>=1:raise ValueError("Axial branch is evanescent at a nominally propagating guide")
    propagation_k=(2*np.arcsin(normalized)/pitch if axial else transverse_k)
    # Measured Fourier convention is exp(+i omega t). A mode propagating to the negative-x
    # output gains phase along its positive path length from the wide end of the taper.
    return {"phase_rad":float(propagation_k@length),"native_local_beta_rad_per_um":np.interp([-27,-10],x,propagation_k).tolist(),
            "pitch_limits_nm":(1000*np.array([pitch.min(),pitch.max()])).tolist(),"vertical_slab_index":float(n),
            "integrated_length_um":float(length.sum())}


def group_delay(ax,z,dt,tap,wave_nm,half_nm,axial=True):
    waves=(wave_nm-half_nm,wave_nm+half_nm)
    p=[model_phase(ax,z,dt,tap,v,axial)["phase_rad"] for v in waves]
    om=2*np.pi*C/(np.asarray(waves)/1000)
    return float((p[1]-p[0])/(om[1]-om[0]))


def field_wavenumber(receipt,x0):
    m=json.loads(receipt.read_bytes());raw=receipt.with_suffix(".npz")
    if sha(raw)!=m["slice_sha256"]:raise ValueError("Native Ey cut changed")
    with np.load(raw) as a:
        x,z,field=a["x_um"],a["z_um"],a["Ey"]
        j=int(np.searchsorted(z,.13));w=(.13-z[j-1])/(z[j]-z[j-1]);ey=(1-w)*field[:,j-1]+w*field[:,j]
    grid=np.linspace(5.,23.,3601)
    measured={}
    for size in (6.,8.):
        d=x-x0;mask=abs(d)<=size/2
        weighted=np.gradient(x)[mask]*(.5+.5*np.cos(2*np.pi*d[mask]/size))
        samples=ey[mask].astype(float)
        samples-=np.average(samples,weights=weighted)
        amplitude=abs(np.exp(-1j*np.outer(grid,d[mask])) @ (weighted*samples))
        peak=int(np.argmax(amplitude))
        if peak in (0,len(grid)-1):raise ValueError("Native optical carrier lies outside the tested spatial band")
        measured[str(size)]=float(grid[peak])
    return {"detector_time_fs":m["detector_sample_fs"],"source_sha256":m["slice_sha256"],"x_um":x0,"z_um":.13,
            "native_abs_kx_rad_per_um_by_window_um":measured}


def evaluate(data):
    native=data/"full-exact"
    tap=settings("tidy3d",12)
    wave_nm=np.array([1500.,1525.,1550.,1575.,1600.])
    cases={};metrics={}
    for mesh in (40,20):
        f=native/f"tidy3d-mirror-y-{mesh}nm-device-run-gpu.json"
        m=json.loads(f.read_bytes());ar=f.with_suffix(".npz")
        if sha(ar)!=m["raw_sha256"]:raise ValueError("Native device archive digest differs")
        with np.load(ar) as a: x,z=a["edges_x_um"],a["edges_z_um"]
        dt=m["dt_seconds"]*1e15;metrics[mesh]=(x,z,dt)
        models=[model_phase(x,z,dt,tap,v) for v in wave_nm]
        slices=sorted((data/"transient").glob(f"tidy3d-{mesh}nm-device-*.json"),key=lambda p:json.loads(p.read_bytes())["detector_sample_fs"])
        if len(slices)!=2:raise ValueError("The two registered native detector times are required")
        carriers=[field_wavenumber(p,center) for p,center in zip(slices,(-10.,-27.),strict=True)]
        cases[mesh]={"native_receipt_sha256":sha(f),"dt_fs":dt,"phase_rad":[v["phase_rad"] for v in models],
                     "center_model":models[2],"group_delay_fs":[group_delay(x,z,dt,tap,1550.,h) for h in (1.,.5)],
                     "continuous_axial_group_delay_fs":group_delay(x,z,dt,tap,1550.,.5,False),
                     "native_spatial_carriers":carriers,
                     "vertical_wall_span_1p15_1p45_index_change":model_phase(x,z,dt,tap,1550,wall_span=1.15)["vertical_slab_index"]-models[2]["vertical_slab_index"]}
    coarse,fine=cases[40],cases[20]; raw=json.loads((data/"portable-execution/tidy3d-20/spectrum.json").read_bytes())
    measured=np.array(raw["mesh_comparison"]["guide_phase_delta_rad"])
    predicted=np.array(fine["phase_rad"])-coarse["phase_rad"]
    wrapped=lambda x:np.angle(np.exp(1j*x))
    # Holding the finer transverse mode basis and timestep fixed isolates the x-cell dispersion.
    ax,z,dt=metrics[20]
    axial_control=[model_phase(ax,z,dt,tap,v)["phase_rad"]-model_phase(metrics[40][0],z,dt,tap,v)["phase_rad"] for v in wave_nm]
    no_axial=[model_phase(ax,z,dt,tap,v,False)["phase_rad"]-model_phase(metrics[40][0],z,dt,tap,v,False)["phase_rad"] for v in wave_nm]
    # Independent bound: scalar nodal solver against analytic fundamental TE of a symmetric slab.
    z0=np.linspace(-2.,2.,2001); eps=np.where(abs(z0)<tap["height"]/2,tap["n_si"]**2,tap["n_oxide"]**2)
    at_boundary=np.isclose(abs(z0),tap["height"]/2,atol=1e-13,rtol=0)
    eps[at_boundary]=(tap["n_si"]**2+tap["n_oxide"]**2)/2
    analytic=continuous_te(tap,tap["height"],1.55);discrete=vertical_beta(z0,eps,2*np.pi/1.55)/(2*np.pi/1.55)
    if abs(analytic-discrete)>.0003 or max(abs(np.asarray(no_axial)))>.002:
        raise ValueError("Independent slab or zero-axial contrast control failed")
    return {"scope":"Diagnostic scalar effective-index approximation to the unetched finite taper. The solver uses actual nonuniform z material values, a lateral TM slab, actual time steps and each physical x cell. It excludes guided-mode mixing, grating radiation and vector sidewall corrections.",
       "wavelength_nm":wave_nm.tolist(),"cases":cases,"fine_minus_coarse_phase_unwrapped_rad":predicted.tolist(),
       "fine_minus_coarse_phase_principal_rad":wrapped(predicted).tolist(),"measured_S21_principal_change_rad":measured.tolist(),
       "measured_minus_model_principal_rad":wrapped(measured-predicted).tolist(),"fixed_fine_transverse_and_dt_x_only_unwrapped_rad":axial_control,
       "zero_axial_dispersion_control_rad":no_axial,"center_predicted_one_way_group_delay_change_fs":fine["group_delay_fs"][-1]-coarse["group_delay_fs"][-1],
       "symmetric_slab_control":{"analytic_neff":analytic,"independent_nodal_neff":float(discrete)},
       "limits":"A real snapshot gives spatial carrier magnitude only. Broadband excitation and finite windows limit interpretation. Principal S21 includes all source, grating and taper effects, including multiple branches. The independent propagation estimate does not de-embed native S or auto-award a calibration gate."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(evaluate(a.data),indent=2,allow_nan=False)+"\n")

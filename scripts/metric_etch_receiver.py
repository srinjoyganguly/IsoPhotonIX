"""Cross-project actual guide fields on both physical grids with each SDK basis held fixed."""
import numpy as np

from scripts.calibrate_finite_grating import normal_flux
from scripts.measure_finite_metric import array_sha
from scripts.measure_metric_delayed_return import complex_history
from scripts.qualify_finite_metric import sdk_basis, widths


def centers(edges):
    return (edges[1:] + edges[:-1]) / 2


def remap(samples, source, target):
    """Complex linear interpolation of colocated fields. Never extrapolate at either edge."""
    a, b = centers(source), centers(target)
    if (samples.shape[-1] != a.size or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0)
            or b[0] < a[0] or b[-1] > a[-1]):
        raise ValueError("The receiver cannot extrapolate beyond its measured aperture")
    right = np.clip(np.searchsorted(a, b), 1, a.size-1)
    u = (b-a[right-1])/(a[right]-a[right-1])
    return samples[..., right-1] * (1-u) + samples[..., right] * u


def plane(folder, row):
    def archive(role):
        return folder/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.npz"

    with np.load(archive("reference")) as source:
        incident = source["upper"][-1,...,0].astype(complex)
        top = [source["upper_"+a+"_edges_um"] for a in ("x","y")]
    with np.load(archive("device")) as raw:
        ey = raw["port_y_edges_um"]
        ez = raw["port_z_edges_um"]
        fields = raw["output"][-3:,:,:,0].astype(complex)
        mode, neff = sdk_basis(raw)
    if array_sha(mode) != row["receiver_sha256"] or neff.tolist() != row["receiver_neff"]:
        raise ValueError("Unexpected local SDK receiver")
    gauge = row["common_physical_planes"]
    result = dict(incident=incident, top=top, y=ey, z=ez, mode=mode, fields=fields,
                  dt=row["native"]["reference"]["dt_seconds"],
                  gauge=np.array(gauge["gauge_real"]) + 1j*np.array(gauge["gauge_imag"]))
    # Direct weighted reciprocal flux, independent of the production overlap routine.
    np.testing.assert_allclose(project(result, result, fields)[-1], complex_history(row["spectrum"]["s21"]),
                               rtol=0, atol=1e-11)
    return result


def project(origin, receiver, fields, inset=None):
    """Reverse-propagating TE0 amplitude, on a common orientation and measured incident power."""
    def edge(key):
        return inset.get(key, 0.) if isinstance(inset, dict) else (inset or 0.)
    x, y = origin["top"]
    beam = widths(x, True, edge("upper_x"))[:,None] * widths(y, True, edge("upper_y"))[None,:]
    pin = -normal_flux(origin["incident"]*np.sqrt(beam), 1.)
    area = (widths(receiver["y"], True, edge("port_y"))[:,None]
            * widths(receiver["z"], False, edge("port_z"))[None,:])
    e, h = receiver["mode"]
    signed = e[:,1]*h[:,2].conj() - e[:,2]*h[:,1].conj()
    mode_power = .5*np.sum(signed.real*area, axis=(-2,-1))
    if not np.all((pin > 0) & (mode_power > 0)):
        raise ValueError("Invalid incident or receiver power")
    eh = fields[:,:,1]*h[:,2].conj() - fields[:,:,2]*h[:,1].conj()
    he = e[:,1].conj()*fields[:,:,5] - e[:,2].conj()*fields[:,:,4]
    return ((area*(eh-he)).sum(axis=(-2,-1))/(4*np.sqrt(mode_power*pin))) / origin["gauge"]


def incident_difference(before, after):
    x, y = before["top"]
    weight = widths(x, True)[:,None]*widths(y, True)[None,:]
    power = lambda f: np.sum(abs(f)**2*weight, axis=(1,2,3))
    a, b = before["incident"], after["incident"]
    # FDTDX 0.6.3 PhasorDetector pulse mode stores the sum, with no dt factor.
    ratio = after["dt"]/before["dt"]
    pa,pb = (-normal_flux(v*np.sqrt(weight),1.) for v in (a,b))
    if not np.all((pa>0) & (pb>0)):
        raise ValueError("Non-positive incident power")
    x = a/(np.sqrt(pa)*before["gauge"])[:,None,None,None]
    y = b/(np.sqrt(pb)*after["gauge"])[:,None,None,None]
    return dict(raw_dft_relative_l2=np.sqrt(power(b-a)/power(a)).tolist(),
                integrated_relative_l2=np.sqrt(power(b*ratio-a)/power(a)).tolist(),
                integrated_power_ratio=(ratio**2*pb/pa).tolist(),
                calibrated_relative_l2=np.sqrt(power(y-x)/power(x)).tolist(),
                gauge_delta_rad=np.angle(after["gauge"]*before["gauge"].conj()).tolist())


def transfer(origin, receiver):
    """Project the last three transferred guide planes, preserving all native crop and drift limits."""
    np.testing.assert_array_equal(origin["y"], receiver["y"])
    fields = remap(origin["fields"], origin["z"], receiver["z"])
    history = project(origin, receiver, fields)
    p = abs(history)**2
    crops = [.05, .1]
    axes = dict(zip(("upper_x","upper_y"),origin["top"], strict=True),port_y=receiver["y"],port_z=receiver["z"])
    for name, edges in axes.items():
        for k in (1, 2):
            crops.append({name:(edges[k]-edges[0],edges[-1]-edges[-1-k])})
    crop = np.max([abs(abs(project(origin, receiver, fields, c)[-1])**2-p[-1]) for c in crops],axis=0)
    stable = (crop <= .005) & (np.max(abs(np.diff(p,axis=0)),axis=0) <= .003)
    phase = np.max(abs(np.angle(history[1:]*history[:-1].conj())),axis=0)
    return history[-1], stable, stable & (phase <= .05) & (abs(history[-1]) >= .02)


def longitudinal(origin, receiver, area):
    """Measured Ex and Hx relative to the fixed target, after incident calibration only."""
    def calibrated(plane):
        x, y = plane["top"]
        beam = widths(x, True)[:,None]*widths(y, True)[None,:]
        power = -normal_flux(plane["incident"]*np.sqrt(beam), 1.)
        if not np.all(power > 0) or not np.allclose(abs(plane["gauge"]), 1):
            raise ValueError("Invalid input gauge or power")
        return plane["fields"][-1]/(np.sqrt(power)*plane["gauge"])[:,None,None,None]

    a = remap(calibrated(origin), origin["z"], receiver["z"])
    b = calibrated(receiver)
    norm = lambda v: np.sum(area*abs(v)**2,axis=(-2,-1))
    fidelity, relative = [], []
    for k in (0, 3):
        x,y = a[:,k], b[:,k]
        u,v = norm(x),norm(y)
        inner = np.sum(area*x.conj()*y,axis=(-2,-1))
        diff = norm(x-y)
        valid = (u > 0) & (v > 0)
        fidelity.append([float(abs(inner[i])**2/(u[i]*v[i])) if ok else None for i,ok in enumerate(valid)])
        relative.append([float(np.sqrt(diff[i]/v[i])) if ok else None for i,ok in enumerate(valid)])
    return fidelity, relative


def overlap(origin, receiver):
    """Weighted SDK basis fidelity and longitudinal E and H mismatch in the common phase gauge."""
    basis = remap(origin["mode"], origin["z"], receiver["z"])
    target = receiver["mode"]
    area = widths(receiver["y"], True)[:,None]*widths(receiver["z"], False)[None,:]
    dot = lambda a, b: (area*a.conj()*b).sum(axis=(-3,-2,-1))
    fidelity = abs(dot(basis,target))**2 / (dot(basis,basis)*dot(target,target)).real
    ex_hx = target[:,:,:1]
    difference = basis[:,:,:1] - ex_hx
    ratio = np.sqrt(dot(difference,difference).real / dot(ex_hx,ex_hx).real)
    measured, relative = longitudinal(origin, receiver, area)
    return dict(mode_overlap_squared_E_H=fidelity.tolist(),longitudinal_mode_relative_l2_Ex_Hx=ratio.tolist(),
                longitudinal_field_overlap_squared_Ex_Hx=measured, longitudinal_field_relative_l2_Ex_Hx=relative)


def common(before, after, data, use_control):
    origin, receiver = (after, before) if use_control else (before, after)
    sample, stable, valid = transfer(origin, receiver)
    control, refined = (complex_history(row["spectrum"]["s21"]) for row in data)
    a,b = (control,sample) if use_control else (sample,refined)
    delta = 100*(abs(b)**2-abs(a)**2)
    phase = np.angle(b*a.conj())
    for row in data:
        stable &= row["temporal_aperture_power_qualified"]
        valid &= row["guide_time_phase_qualified"]
    return dict(power_delta_pp=delta.tolist(), guide_phase_delta_rad=phase.tolist(),
                power_pass=(stable & (abs(delta)<=1)).tolist(),
                phase_pass=(stable & valid & (abs(phase)<=.1)).tolist(),
                **overlap(origin, receiver))

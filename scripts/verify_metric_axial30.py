"""Independent guide contraction. Inherit eligibility only, never the measured amplitudes."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

DOC = Path(__file__).resolve().parents[1]/"docs/verification"
PLAN = DOC/"finite-fiber-axial30-protocol.json"
FORECAST = DOC/"finite-fiber-axial30-forecast.json"
AXES = ("upper_x_edges_um","upper_y_edges_um","port_y_edges_um","port_z_edges_um","wavelength_um")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path,pin=None):
    if pin and sha(path)!=pin:
        raise ValueError("Changed receipt "+path.name)
    with (gzip.open if path.suffix==".gz" else open)(path,"rb") as f:
        return json.load(f)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11,equal_nan=False)


def area(x,y,port=False):
    # Clip Voronoi intervals to the physical plane. Only z is cell-centred.
    def weights(edges,node):
        pos = edges[:-1] if node else (edges[:-1]+edges[1:])/2
        w = np.diff(np.r_[edges[0],(pos[1:]+pos[:-1])/2,edges[-1]])
        if not np.all(w>0):
            raise ValueError("Reversed intervals")
        return w
    return np.outer(weights(x,True),weights(y,not port))


def flux(a,b,axis,weights):
    return np.sum(np.cross(a,b,axis=0)[axis]*weights)


def guide(field,mode,weights,pin,gauge):
    """The mode travels +x. Subtract the H contribution to measure the -x channel."""
    e,h = mode
    pm = flux(e,h.conj(),0,weights).real/2
    if not (pin>0 and pm>0 and abs(gauge)>0):
        raise ValueError("Invalid guide normalization")
    electric = flux(field[:3],h.conj(),0,weights)
    magnetic = flux(e.conj(),field[3:],0,weights)
    return (electric-magnetic)/(4*np.sqrt(pm*pin)*gauge)


def phase(field,x,y,wave,dx):
    """Downward Ey from Cartesian angular admittance at z=.93 µm."""
    from scipy.ndimage import map_coordinates
    axes=[a[0]+dx*np.arange(1+int((a[-1]-a[0])/dx)) for a in (x,y)]
    indices = np.meshgrid(*[np.interp(v,a,np.arange(len(a))) for v,a in zip(axes,(x,y))],indexing="ij")
    ey,hx,hy = (np.fft.fft2(map_coordinates(field[i],indices,order=1)) for i in (1,3,4))
    kx,ky = np.meshgrid(*[np.fft.fftfreq(len(v),dx)*wave for v in axes],indexing="ij")
    z2 = 1-kx**2-ky**2
    valid = z2>np.cos(np.deg2rad(80))**2
    down = ey+((1-ky**2)*hx+kx*ky*hy)/np.sqrt(np.where(valid,z2,1))
    beam = np.fft.ifft2(np.where(valid,down,0))/2
    sample = np.interp(3.6,axes[0],[np.interp(0,axes[1],row) for row in beam])
    if not abs(sample)>=.02*abs(beam).max() or sample==0:
        raise ValueError("Weak phase anchor")
    return sample/abs(sample)


def load(folder,prior,host=None):
    values = []
    for role in ("reference","device"):
        f = folder/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        pin = prior["timings"][role]
        m = read(f,None if host else pin["receipt_sha256"])
        if host:
            request = host["stages"][role]
            # Check GPU delay against the original GPU trace, never against CPU preflight.
            if (request["control_sha256"]!=pin["receipt_sha256"] or
                    any(m[k]!=v for k,v in request["metadata"].items()
                        if k not in ("setup_backend","source_delay_sha256"))):
                raise ValueError("Unregistered stage")
        archive = f.with_suffix(".npz")
        ref = role=="reference"
        if (sha(archive)!=m["raw_sha256"] or m["actual_execution_device"]!="cuda:0"
                or m["dt_seconds"]!=36e-18 or m["source_eh_sha256"]!=prior["source_eh_sha256"]
                or m["source_delay_sha256"]!=prior["delay_sha256"]
                or m["executed_steps"]!=(16667 if ref else 70000)):
            raise ValueError("Changed native acquisition")
        with np.load(archive) as d:
            if ref:
                coords = {k:d[k] for k in AXES}
                values.append(d["upper"][-1,...,0].astype(complex))
            else:
                for k,v in coords.items():
                    np.testing.assert_array_equal(d[k],v)
                close(m["window_fs"],prior["window_fs"])
                values.append(d["output"][:,:,:,0].astype(complex))
    return coords,*values


def receivers(root,coords,prior):
    from scripts.qualify_finite_metric import sdk_basis
    old = read(DOC/"finite-fiber-etch-z.json","c37b506519a6d5c9f70ac9ae2acdedf3c7e30bcf5fccb9142f7e3b8c360c560c")
    path = root/"etch-z/etch-z-20nm-control/native/tidy3d-mirror-y-20nm-device-run-gpu.npz"
    if sha(path)!=old["timing"]["etch-z-20nm-control"]["device"]["raw_sha256"]:
        raise ValueError("Changed 20 nm support")
    with np.load(path) as f:
        common = {k:f[k] for k in AXES[2:]}
    np.testing.assert_array_equal(coords[AXES[2]],common[AXES[2]])
    for grid,pin in ((coords,prior["receiver_sha256"]),(common,old["control"]["receiver_sha256"])):
        with redirect_stdout(sys.stderr):
            basis,_ = sdk_basis(grid)
        if hashlib.sha256(basis.tobytes()).hexdigest()!=pin:
            raise ValueError("Different SDK receiver")
        yield grid[AXES[3]],basis


def measure(data,modes,prior,indices):
    from scipy.interpolate import interp1d
    coords,top,outputs = data
    x,y,u,z,waves = coords.values()
    close(waves,prior["wavelength_um"])
    start, = np.flatnonzero(x==prior["x_edges_um"][1])
    beam = area(x,y)
    pin = np.array([-flux(f[:3],f[3:].conj(),2,beam).real/2 for f in top])
    g0,g = [np.array([phase(f[:,start:],x[start:-1],y[:-1],w,dx)
                     for f,w in zip(top,waves,strict=True)]) for dx in (.08,.04)]
    phase_ok = abs(np.angle(g/g0))<=.01
    def centers(a):
        return (a[:-1]+a[1:])/2
    for i in indices:
        amplitudes = []
        for target,mode in modes:
            weights = area(u,target,True)
            fields = outputs[i]
            if not np.array_equal(target,z):
                fields = interp1d(centers(z),fields,bounds_error=True)(centers(target))
            amplitudes.append(np.array([guide(f,mode[:,k],weights,pin[k],g[k]) for k,f in enumerate(fields)]))
        yield pin,g,phase_ok,amplitudes


def check_epoch(value,record):
    pin,g,available,amps = value
    close(pin,record["incident_power"])
    np.testing.assert_array_equal(available,record["phase_anchor_qualified"])
    for a,s,p in zip(amps,(record["spectrum"]["s21"],record["common"]["amplitude"]),
                     (record["power"],record["common"]["power"]),strict=True):
        close(a,np.array(s["real"])+1j*np.array(s["imag"]))
        close(abs(a)**2,p)


def masked(values,valid,saved):
    np.testing.assert_array_equal([v is not None for v in saved],valid)
    close(values[valid],[v for v in saved if v is not None])


def compare(first,last,forecast,records,vendor):
    result = {}
    for i,key in enumerate(("direct","common_20nm")):
        a,b = first[-1][i],last[-1][i]
        dp = 100*(abs(b)**2-abs(a)**2)
        angle = np.angle(np.exp(1j*(np.angle(b)-np.angle(a))))
        row = dict(s21_real=b.real.tolist(),s21_imag=b.imag.tolist(),power=(abs(b)**2).tolist(),
                   power_delta_pp=dp.tolist(),guide_phase_delta_rad=angle.tolist())
        if forecast is not None:
            residual = np.angle(np.exp(1j*(angle-forecast)))
            row["forecast_residual_rad"] = residual.tolist()
        if records:
            before,after,contrast = records
            ref = contrast[key]
            if i:
                p,q = before["common"],after["common"]
                pv = np.logical_and(p["qualified"],q["qualified"])
                valid = pv & p["phase_valid"] & q["phase_valid"]
            else:
                pv = np.logical_and(before["temporal_aperture_power_qualified"],after["temporal_aperture_power_qualified"])
                valid = pv & before["guide_time_phase_qualified"] & after["guide_time_phase_qualified"]
            close(dp,ref["power_delta_pp"])
            masked(angle,valid,ref["phase_delta_rad" if i else "guide_phase_delta_rad"])
            row["guide_phase_delta_rad"] = np.where(valid,angle,None).tolist()
            for name,actual in (("power_available",pv),("phase_available",valid),
                                ("power_pass",pv&(abs(dp)<=1)),("phase_pass",valid&(abs(angle)<=.10))):
                np.testing.assert_array_equal(actual,ref[name])
                row[name] = actual.tolist()
            if forecast is not None:
                score = ref["prediction"]
                masked(residual,valid,score["residual_rad"])
                np.testing.assert_array_equal(valid,score["available"])
                np.testing.assert_array_equal(valid&(abs(residual)<=.10),score["passed"])
                row["forecast_residual_rad"] = np.where(valid,residual,None).tolist()
                row["forecast_pass"] = (valid&(abs(residual)<=.10)).tolist()
            if not i:
                e = 100*(abs(b)**2-vendor)
                max_error = np.max(abs(100*(abs(b)**2-vendor*10**np.array([[-.008],[.008]]))),axis=0)
                q = np.array(after["temporal_aperture_power_qualified"])
                close(e,after["vendor"]["error_pp"])
                np.testing.assert_array_equal(q&(abs(e)<=2),after["vendor"]["nominal"])
                np.testing.assert_array_equal(q&(max_error<=2),after["vendor"]["throughout"])
                row["vendor_error_pp"] = e.tolist()
                row["nominal"] = (q&(abs(e)<=2)).tolist()
                row["throughout"] = (q&(max_error<=2)).tolist()
        else:
            row["scope"] = "Raw values only. Timing and support eligibility unchecked."
        result[key] = row
    if records:
        for name in ("power_pass","phase_pass"):
            np.testing.assert_array_equal(np.logical_and(*(v[name] for v in result.values())),contrast["joint"][name])
    return result


def verify(root,historical,check):
    plan = read(PLAN)
    prior = read(DOC/"finite-fiber-collection.json.gz",plan["control"])
    data = load(root/"collection/upper-wide/native",prior)
    modes = list(receivers(root,data[0],prior))
    early,old = measure(data,modes,prior,[13,-1])
    anchor = prior["anchor"]
    close(old[1],np.array(anchor["gauge_real"])+1j*np.array(anchor["gauge_imag"]))
    a,b = prior["at_1920"],prior["at_2520"]
    check_epoch(early,a)
    check_epoch(old,b)
    vendor = np.array(prior["vendor_power"])
    control = compare(early,old,None,(a,b,prior["duration"]),vendor)
    if historical:
        return control
    prediction = read(FORECAST)
    host = read(root/"axial30/preflight.json",prediction["preflight_sha256"])
    close(host["forecast_rad"],prediction["forecast_rad"])
    trial = load(root/"axial30/taper-inner-30nm/native",prior,host)
    for k in AXES:
        np.testing.assert_array_equal(data[0][k],trial[0][k])
    new, = measure(trial,modes,prior,[-1])
    records = None
    if check:
        report = read(check)
        if (report["prediction"]!=prediction or report["protocol_sha256"]!=sha(PLAN)
                or report["receiver_sha256"]!=prior["receiver_sha256"]
                or report["forecast_sha256"]!=sha(FORECAST)):
            raise ValueError("Different experiment")
        check_epoch(old,report["original"])
        check_epoch(new,report["refined"])
        close(new[1],np.array(report["anchor"]["gauge_real"])+1j*np.array(report["anchor"]["gauge_imag"]))
        close(report["vendor_power"],vendor)
        records = report["original"],report["refined"],report["axial"]
    return compare(old,new,np.array(prediction["forecast_rad"]),records,vendor)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--historical",action="store_true")
    g.add_argument("--compare",type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.root,args.historical,args.compare),allow_nan=False))

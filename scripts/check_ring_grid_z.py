"""Check ring spectra by time-domain interpolation before quadrature.

Run python -m scripts.check_ring_grid_z from the repository root. Hardware
and restart admission are reviewed separately in review_ring_grid_z.
"""
import argparse
from pathlib import Path
import json
from hashlib import sha256
import numpy as np

W = np.sort(np.r_[np.arange(15000,16001)/1e4, 1.5483870967741937, 1.5500920771652973])
K = 2*np.pi/W
MODE = W.searchsorted(1.5483870967741937)
ROLES = ("bottom-reference","top-reference","plus-half")


def fields(folder,r,role):
    path = folder/f"r{r}-{role}-t1.npz"
    rec = json.loads(path.with_suffix(".json").read_bytes())
    if sha256(path.read_bytes()).hexdigest()!=rec["arrays_sha256"] or rec["identity_errors"]:
        raise ValueError("Unverified trace")
    with np.load(path) as d:
        for name,digest in (rec["source_and_offsets_sha256"]|rec["basis_sha256"]).items():
            if sha256(d[name].tobytes()).hexdigest()!=digest:
                raise ValueError("Source or basis digest")
        u = d["time_um_c"]
        np.testing.assert_allclose(u,np.arange(1,len(u)+1)*u[0],atol=1e-12,rtol=1e-12)
        basis = d.get("projection_wavelengths_um",np.array([1.49,1.52,1.55,1.58,1.61]))
        prior = np.interp(W,basis,d["mode_neff"][0])
        a = d["projections"].astype(float)
    cuts = np.floor(len(u)*np.array([.8,.9,1.])).astype(int)-1
    out = np.empty((3,len(W),4,2),complex)
    for i,w in enumerate(W):
        j = basis.searchsorted(w)
        wgt = (w-basis[j-1])/(basis[j]-basis[j-1])
        y = a[:,:,j-1]+wgt*(a[:,:,j]-a[:,:,j-1])
        out[:,i] = np.cumsum(np.exp(1j*K[i]*u)[:,None,None]*y,axis=0)[cuts]*u[0]
    return out, np.asarray(rec["native_port_planes_x_um"]), prior


def reference(data):
    a,x,n = data
    transfer = a[:,:,1,0]/a[:,:,0,0]
    length = x[1]-x[0]
    # Unwrap globally. The first modal index fixes the initial winding only.
    phi = np.unwrap(np.angle(transfer),axis=1)
    phi += (2*np.pi)*np.round((n[0]*K[0]*length-phi[:,0:1])/(2*np.pi))
    valid = (abs(phi-n*K*length)<np.pi/2)&(np.gradient(phi,K,axis=1)>0)&(abs(abs(transfer)**2-1)<.04)
    valid &= abs(transfer-transfer[-1])<=.03
    inc = abs(a[-1,:,0,0])
    mask = valid.all(axis=0)&(inc>.03*inc.max())&(np.max(abs(np.diff(phi)))<np.pi)
    return phi/length, mask, abs(a[-1,:,0,1])/inc


def response(lo,hi,dev,r):
    beta,lower,ref = reference(lo)
    top,upper,other = reference(hi)
    f,x,_ = dev
    a = f[:,:,[0,1,2,3],[1,0,1,0]]
    a[:,:,0] -= lo[0][:,:,0,1]
    inc = lo[0][:,:,0,0]
    load = f[-1,:,0,0]/inc[-1]
    # Move all comparison planes with the +half-cell displacement in x.
    dx = np.array([-3.85,3.85,-3.85,3.85])+.5/r-x
    out = np.stack([-beta,beta,-top,top],axis=-1)
    s = a/inc[:,:,None]*np.exp(1j*(out*dx-beta[:,:,None]*dx[0]))
    power = abs(s)**2
    peak = []
    for low,high in [(1.51,1.535),(1.535,1.562),(1.562,1.59)]:
        region = np.flatnonzero((W>=low)&(W<high))
        ids = region[power[:,region,2].argmax(axis=1)]
        peak.append((W[ids],power[np.arange(3),ids,2]))
    good = lower&upper&(abs(abs(load)-1)<.05)&(abs(np.angle(load))<.06)&(power[-1].sum(axis=1)<=1.05)
    pm = good[:,None]&(abs(power-power[-1]).max(axis=0)<=.02)
    delta = abs(s-s[-1]).max(axis=0)
    noise = np.stack([ref,ref,other,other],axis=1)
    floor = np.maximum(.02,3*np.maximum(delta,noise))
    ph = pm&(abs(s[-1])>floor)&(delta<=.03)&(abs(np.angle(s*s[-1].conj())).max(axis=0)<=.05)
    return s,pm,ph,np.array(peak)


def replay(folder,r):
    from scripts import loaded_ring_x_spectra as published
    rows = [fields(folder,r,role) for role in ROLES]
    s,pm,ph,peaks = response(*rows,r)
    b,h,f = [published.native(folder,r,k) for k in ROLES]
    original = published.extract(f,published.straight(b),published.straight(h))
    if not original["stability"]["usable_spectrum"]:
        raise ValueError("Unstable ring")
    np.testing.assert_array_equal(W,published.WAVES)
    np.testing.assert_allclose(s,original["s_shared"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(abs(s)**2,original["power"],atol=1e-10,rtol=0)
    for mask,key in ((pm,"power_valid"),(ph,"phase_valid")):
        np.testing.assert_array_equal(mask,original[key])
    for (waves,power),p in zip(peaks,published.peaks(original),strict=True):
        np.testing.assert_array_equal(waves,p["window_peak_um"])
        np.testing.assert_allclose(power,p["window_peak_power"],atol=1e-10,rtol=0)
    beta = []
    for row in rows[:2]:
        k,mask,_ = reference(row)
        if not mask[MODE]:
            raise ValueError("Invalid straight control")
        beta.append(k[:,MODE])
    print(folder,peaks[:,:,2],abs(s-original["s_shared"]).max(),flush=True)
    return peaks[:,0,2],np.array(beta)/K[MODE]


def check(data,r):
    from scripts import prepare_ring_grid_z as spec
    spec.check_forecast()
    f = json.loads(spec.FORECAST.read_bytes())["meshes"][str(r)]
    folder = data/"ring-grid-z"/str(r)
    memory = json.loads((folder/"fresh-memory.json").read_bytes())
    for role in ("reference","device"):
        flags = memory["roles"][role]["memory_identity"]["allocator_flags"]
        if flags["XLA_CLIENT_MEM_FRACTION"]!="0.375" or flags["XLA_PYTHON_CLIENT_PREALLOCATE"]!="false":
            raise ValueError("Require clean repeat")
    signs = ("failed to allocate","out of memory","resource_exhausted","cuda_error_out_of_memory",
             "allocation failed","memoryerror","oom when allocating")
    for key in ("memory",*(f"r{r}-{role}-t1" for role in ROLES)):
        logs = list(folder.glob(key+"-*.log"))
        if not logs or any(s in text for text in (p.read_text().lower() for p in logs) for s in signs):
            raise ValueError("Missing log or failed allocation")
    x,a = replay(spec.checked_parent(data,r),r)
    y,b = replay(folder,r)
    np.testing.assert_array_equal(x,f["peaks_um"])
    groups = -1/(2*np.pi*3.1*np.diff(1/x))
    np.testing.assert_allclose(groups,f["group_indices"],atol=1e-12,rtol=0)
    observed = 1000*(y[1]-x[1])
    print("zero minus half (nm)",observed,"no motion",abs(observed)<=.3000000001)
    for crop,d in f["control"].items():
        e = abs(b-a-d["delta_n"]["straight"]).max()
        print(crop,"index error",e,e<=.0005)
    for name,branches in (("straight",["straight"]),("with_bend",["1","-1"])):
        vals = np.array([1000*x[1]*d["delta_n"][k]/groups for k in branches for d in f["control"].values()])
        bounds = [vals.min(),vals.max()]
        np.testing.assert_allclose(bounds,f["motion_zero_minus_half_nm"][name],atol=1e-12,rtol=0)
        worst = abs(vals-observed).max()
        print(name,bounds,"worst error (nm)",worst,worst<=.30)
    return x[1],y[1]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=int,choices=(24,28))
    mesh = parser.parse_args().mesh
    results = [check(Path("datasets"),r) for r in (24,28) if mesh in (r,None)]
    if len(results)==2:
        h,z = 1000*np.diff(results,axis=0)[0]
        print("cross-mesh half, zero, D (nm)",h,z,z-h)

"""Cross-check native grating tooth depths with continuum TE Fourier scattering and independent Meep flux."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.periodic import solve_periodic
from scripts.calibrate_finite_grating import grid, settings
from scripts.grating_tooth_depth import fraction, previous_average
from scripts.qualify_fiber_apertures import ROOT, sha

PROTOCOL = ROOT / "docs/verification/finite-fiber-periodic-tooth-protocol.json"
WAVES = np.linspace(1.5,1.6,41)
TAGS = ("volume-average", "residual-depth-only", "residual-and-tooth-depth", "direct-yee")


def layer(thickness, ridge, groove=None):
    return dict(thickness_um=float(thickness), ridge_index=float(ridge), groove_index=float(ridge if groove is None else groove),
                fill=1. if groove is None or groove == ridge else .8)


def continuous_layers():
    return [layer(.42,1.44), layer(.16,3.47,1.44), layer(.1,3.47), layer(2.,1.44)]


def sampled_layers(mesh, tag):
    # Compare only the vertical Yee-column rule. The periodic Fourier x profile is identical in all models.
    m = settings("tidy3d",mesh,"direct-yee",grating_domain="mirror-y")
    z = grid(m)[2][2]
    step=1/mesh
    ey=z-step/2
    si, ox = m["n_si"]**2, m["n_oxide"]**2
    host=previous_average(np.where(z < -m["oxide_bottom"],si,np.where(z < m["oxide_top"],ox,1.)), 0)
    def sample(height, direct):
        if direct:
            filling=fraction(ey,step,0,height)
        else:
            filling=previous_average(fraction(z,step,0,height),0)
        return np.sqrt(host + (si-ox)*filling)
    ridge=sample(m["height"],tag in ("direct-yee","residual-and-tooth-depth"))
    groove=sample(m["height"]-m["etch"],tag != "volume-average")
    slabs=[]
    for pos, n1, n2 in reversed(list(zip(ey,ridge,groove,strict=True))):
        dz=min(pos+step/2,1.1)-max(pos-step/2,-2.4)
        if dz <= 1e-12:
            continue
        if slabs and abs(n1-slabs[-1]["ridge_index"])<1e-11 and abs(n2-slabs[-1]["groove_index"])<1e-11:
            slabs[-1]["thickness_um"]+=float(dz)
        else:
            slabs.append(layer(dz,n1,n2))
    np.testing.assert_allclose(sum(v["thickness_um"] for v in slabs),3.5,atol=1e-12)
    return slabs


def fourier(layers, half, waves, name, dst):
    config=dict(study_type="periodic-te",period_um=.62,top_index=1.,bottom_index=3.47,incidence_deg=14.5,
                wavelength_um=waves.tolist(),half_orders=half,layers=layers,device="cpu")
    raw=solve_periodic(config)
    if raw["actual_device"] != "CPU / NumPy" or not all(row["valid"] for row in raw["samples"]):
        raise ValueError("The registered local frequency solver did not complete every wavelength.")
    rows=raw["samples"]
    values=np.array([[r["R"],r["T"]] for r in rows])
    archive=dst/(name+".npz")
    if archive.exists():
        raise FileExistsError(f"Preserve {archive.name}. Reuse --from-screen or supply a new data directory.")
    np.savez_compressed(archive, wavelength_um=waves,orders=raw["orders"],
                        r=np.array([r["r_real"] for r in rows])+1j*np.array([r["r_imag"] for r in rows]),
                        t=np.array([r["t_real"] for r in rows])+1j*np.array([r["t_imag"] for r in rows]),
                        order_R=np.array([r["order_R"] for r in rows]),order_T=np.array([r["order_T"] for r in rows]))
    return dict(half_orders=half, layers=layers, raw_arrays_sha256=sha(archive), R_T=values.tolist(),
                max_lossless_closure=float(np.max(abs(values.sum(axis=1)-1))))


def screen(directory):
    directory.mkdir(parents=True,exist_ok=True)
    continuous={n:fourier(continuous_layers(),n,WAVES,"continuous-"+str(n),directory) for n in (9,17,25)}
    gold=np.array(continuous[25]["R_T"])
    delta=np.max(abs(gold-np.array(continuous[17]["R_T"])),axis=0)
    # A zero-contrast layer in air in front of silicon has the same reflected power as one bare interface.
    flat=fourier([layer(.42,1.)],9,np.array([1.55]),"flat-interface",directory)
    angle=np.deg2rad(14.5)
    y0=np.cos(angle);ys=np.sqrt(3.47**2-np.sin(angle)**2)
    fresnel=((y0-ys)/(y0+ys))**2
    np.testing.assert_allclose(flat["R_T"][0][0],fresnel,atol=1e-10,rtol=0)
    rows={}
    for mesh in (12,16,17):
        controls={}
        for tag in TAGS[:-1]:
            result=fourier(sampled_layers(mesh,tag),25,WAVES,f"{tag}-{mesh}",directory)
            difference=np.array(result["R_T"])[:,0]-gold[:,0]
            result.update(mean_abs_R_error_pp=float(100*np.mean(abs(difference))),
                          max_abs_R_error_pp=float(100*np.max(abs(difference))),center_R_error_pp=float(100*difference[20]))
            controls[tag]=result
        if sampled_layers(mesh,"direct-yee") != sampled_layers(mesh,"residual-and-tooth-depth"):
            raise ValueError("Full direct and both vertical corrections must be identical for this y-invariant lamellar test.")
        rows[str(mesh)]=controls
    return dict(protocol_sha256=sha(PROTOCOL),wavelength_um=WAVES.tolist(),continuous=continuous,
                truncate_17_25_max_R_T_difference=delta.tolist(),flat_interface=dict(analytic_R=fresnel,computed_R=flat["R_T"][0][0]),
                continuum_qualified=bool(delta.max()<=.005 and max(v["max_lossless_closure"] for v in continuous.values())<=1e-8),
                vertical_screens=rows)


def reconcile(result, directory):
    gold=np.array(result["continuous"]["25" if "25" in result["continuous"] else 25]["R_T"])
    bins=[]
    for wave in (1500,1550,1600):
        stages=[]
        for mesh in (50,100,150):
            available=sorted(directory.glob(f"r{mesh}-w{wave}-t*.json"))
            if not available:
                continue
            all_windows=[json.loads(p.read_bytes()) for p in available]
            if any(r["protocol_sha256"] != sha(PROTOCOL) for r in all_windows):
                raise ValueError("Native Meep campaign differs from the locked geometry.")
            current=all_windows[-1]
            stages.append(dict(mesh=mesh,receipts=[dict(sha256=sha(p),**r) for p,r in zip(available,all_windows,strict=True)],
                               power=current["signed_R_T"][-1],time=current["time_qualified"],closure=current["closure_qualified"]))
        if [s["mesh"] for s in stages[:2]] != [50,100]:
            raise ValueError("Both initial native Meep meshes are required.")
        target=gold[int(np.flatnonzero(np.isclose(WAVES,wave/1000,rtol=0,atol=1e-9))[0])]
        for i,stage in enumerate(stages):
            err=np.array(stage["power"])-target
            stage["signed_Meep_minus_Fourier_R_T"]=err.tolist()
            stage["compares_to_continuum"]=bool(max(abs(err))<=.015)
            if i:
                change=np.array(stage["power"])-stages[i-1]["power"]
                stage["mesh_delta_R_T"]=change.tolist()
                stage["mesh_stable"]=bool(max(abs(change))<=.015)
        bins.append(dict(wavelength_nm=wave,native=stages))
    result["all_registered_native_gates_passed"] = bool(result["continuum_qualified"] and all(
        case["native"][-1]["time"] and case["native"][-1]["closure"] and
        case["native"][-1]["mesh_stable"] and case["native"][-1]["compares_to_continuum"]
        and all(s["receipts"][-1]["time_qualified"] and s["receipts"][-1]["closure_qualified"] for s in case["native"])
        for case in bins))
    result.update(native_comparison=bins,scope="Total diffraction of one infinitely repeated tooth under a single plane wave, including every propagating order. The finite 20-tooth Gaussian-to-guide observable is a different measurement.")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--fourier-only",action="store_true")
    parser.add_argument("--from-screen", type=Path, help="Reuse the verified local Fourier arrays for a later native comparison.")
    args=parser.parse_args()
    if args.from_screen:
        result=json.loads(args.from_screen.read_bytes())
        if result["protocol_sha256"] != sha(PROTOCOL):
            raise ValueError("The Fourier screen uses a different physical registration.")
        for order, row in result["continuous"].items():
            if sha(args.data / ("continuous-"+order+".npz")) != row["raw_arrays_sha256"]:
                raise ValueError("A continuum Fourier array archive has changed.")
        for mesh, rows in result["vertical_screens"].items():
            for name,row in rows.items():
                if sha(args.data / (name+"-"+mesh+".npz")) != row["raw_arrays_sha256"]:
                    raise ValueError("A sampled vertical grating archive has changed.")
    else:
        result=screen(args.data)
    if not args.fourier_only:
        reconcile(result,args.data)
    with args.output.open("x") as output:
        json.dump(result,output,separators=(",",":"),allow_nan=False)
        output.write("\n")

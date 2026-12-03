"""Bound the material and port contributions to the 3D Ansys grating residual with local optical controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from backend.periodic import solve_periodic
from scripts.lumerical_grating3d import model
from scripts.measure_finite_metric import sha
from scripts.phase_component_comparison import optical_sfile

REFERENCE=Path(__file__).resolve().parents[1]/"docs/verification/v012-grating-commercial-references.json"


def layer(thickness,index,groove=None,fill=1.):
    return {"thickness_um":thickness,"ridge_index":index,"groove_index":index if groove is None else groove,"fill":fill}


def calculate(wave,order,si,ox,tangential,flat=False,omit_substrate=False):
    m=model(22); core=m["fiber_core_n"]
    angle=float(np.rad2deg(np.arcsin(tangential/core)))
    layers=([layer(.48,core)] if flat else [layer(.48,ox),layer(.10,si,ox,m["fill"]),layer(.12,si),layer(1.,ox)])
    chip=ox if omit_substrate else si
    config={"study_type":"periodic-te","period_um":m["period"],"top_index":core,"bottom_index":chip,
            "incidence_deg":angle,"wavelength_um":[wave],"half_orders":order,"layers":layers,"device":"cpu"}
    r=solve_periodic(config);row=r["samples"][0]
    if not row["valid"] or r["actual_device"]!="CPU / NumPy":raise ValueError("The local registered scattering solver did not complete")
    return [row["R"],row["T"]], [row["r_real"][order],row["r_imag"][order]], r["elapsed_s"]


def material_control(data):
    m=model(22);vendor=json.loads(REFERENCE.read_bytes())["lumerical"]
    original=json.loads((data/"full-focusing/lumerical-mirror-y-40nm-reference-run-gpu.json").read_bytes())
    tangential=original["fiber_phase_index"]*np.sin(np.deg2rad(m["angle_deg"]))
    gold=vendor["material_epsilon"]
    si=np.sqrt(gold["Si (Silicon) - Palik"]["real"]);ox=np.sqrt(gold["SiO2 (Glass) - Palik"]["real"])
    if np.any(gold["Si (Silicon) - Palik"]["imaginary"]) or np.any(gold["SiO2 (Glass) - Palik"]["imaginary"]):
        raise ValueError("The preregistration covers lossless filed permittivities")
    wave=np.asarray(vendor["wavelength_um"]);records={}
    for prop in ("constant","filed"):
        orders={}
        for half in (17,25):
            samples=[];signed=[];elapsed=0
            for i,v in enumerate(wave):
                nsi,nox=(si[i],ox[i]) if prop=="filed" else (m["n_si"],m["n_oxide"])
                rt,amp,t=calculate(float(v),half,float(nsi),float(nox),tangential)
                samples.append(rt);signed.append(amp);elapsed+=t
            orders[str(half)]={"total_R_T":samples,"reflected_zero_order_real_imag":signed,"measured_CPU_seconds":elapsed}
        records[prop]=orders
    flat,_,_=calculate(1.55,17,m["n_si"],m["n_oxide"],tangential,flat=True)
    q0=np.sqrt(m["fiber_core_n"]**2-tangential**2);q1=np.sqrt(m["n_si"]**2-tangential**2)
    analytic=((q0-q1)/(q0+q1))**2
    np.testing.assert_allclose(flat[0],analytic,atol=1e-10,rtol=0)
    delta=lambda k:np.array(records[k]["25"]["total_R_T"])-records[k]["17"]["total_R_T"]
    main=np.array(records["constant"]["25"]["total_R_T"]);real=np.array(records["filed"]["25"]["total_R_T"])
    np.testing.assert_allclose(main[2],real[2],rtol=0,atol=1e-11)
    closure=max(np.max(abs(np.sum(x[order]["total_R_T"],axis=1)-1)) for x in records.values() for order in x)
    trunc=max(np.max(abs(delta(v))) for v in records)
    sub,_,_=calculate(1.55,25,m["n_si"],m["n_oxide"],tangential,omit_substrate=True)
    out={"wavelength_um":wave.tolist(),"filed_Si_real_epsilon":gold["Si (Silicon) - Palik"]["real"],
         "filed_SiO2_real_epsilon":gold["SiO2 (Glass) - Palik"]["real"],"native_fiber_phase_index":original["fiber_phase_index"],
         "incidence_tangential_wavevector_over_k0":float(tangential),"study":records,
         "flat_interface_analytic_R":float(analytic),"flat_interface_computed_R":flat[0],
         "max_17_to_25_order_change":float(trunc),"max_lossless_closure":float(closure),
         "independent_Fourier_controls_qualified":bool(trunc<.01 and closure<1e-7),
         "filed_minus_constant_R_T_pp":(100*(real-main)).tolist(),"no_silicon_substrate_center_R_T":sub,
         "substrate_removal_change_pp":(100*(sub-main[2])).tolist(),
         "limits":"A central, infinitely repeated planar tooth returns total plane-wave power into exterior diffraction orders. Neither observable is a finite fiber-to-strip transmission or reciprocal LP01 coefficient."}
    measured={}
    for n in (48,96):
        path=data/"ansys-tooth-material"/f"meep-{n}.json"
        if not path.is_file():continue
        a=json.loads(path.read_bytes());rt=np.array([a["reflection_total"][-1],a["transmission_total"][-1]])
        measured[str(n)]={**a,"native_receipt_sha256":sha(path),"Meep_minus_Fourier_pp":(100*(rt-main[2])).tolist(),
            "time_energy_and_Fourier_gate":bool(a["max_time_difference"]<.003 and abs(a["lossless_closure"])<.01 and np.max(abs(rt-main[2]))<.015)}
    out["independent_Meep_cells_per_exact_pitch"]=measured
    return out


def shape_shift(data,archive,meshes):
    gold=json.loads(REFERENCE.read_bytes())["lumerical"]
    with ZipFile(archive) as z:payload=z.read("gc_strip_te_c_S_params.dat")
    if sha256(payload).hexdigest()!=gold["s_file_sha256"]:raise ValueError("Different original Ansys optical S-file")
    shifts=np.linspace(-20,20,1601);interior=np.array([1525.,1550.,1575.])
    with TemporaryDirectory() as temp:
        dat=Path(temp)/"optical.dat";dat.write_bytes(payload)
        w=(interior[None,:]+shifts[:,None]).ravel()/1000
        s,_,inside=optical_sfile(dat,"grating",w)
        if not np.all(inside):raise ValueError("Refuse to extrapolate the public optical S-file")
        powers=abs(s[:,1].reshape((-1,3)))**2
    grid0=int(np.argmin(abs(shifts)))
    rows={};match=None
    for n in meshes:
        p=data/"portable-execution"/f"lumerical-{n}"/"spectrum.json";r=json.loads(p.read_bytes())
        actual=np.asarray(r["native_power"])[1:4]
        if n==40:
            match=int(np.argmin(np.mean((powers[:,[0,2]]-actual[[0,2]])**2,axis=1)))
        if match is None:raise ValueError("Select the preregistered 40 nm shoulder fit before the 20 nm holdout")
        err_before=100*(actual-powers[grid0]);err_after=100*(actual-powers[match])
        rows[str(n)]={"full_spectrum_sha256":sha(p),"original_residual_pp":err_before.tolist(),
             "translated_vendor_curve_residual_pp":err_after.tolist(),"bins_improved":int(np.sum(abs(err_after)<abs(err_before))),
             "MAE_before_pp":float(np.mean(abs(err_before))),"diagnostic_MAE_after_pp":float(np.mean(abs(err_after)))}
    return {"filed_optical_S_file_sha256":gold["s_file_sha256"],"comparison_wavelength_nm":interior.tolist(),"fit_wavelength_nm":[1525,1575],
       "coarse_diagnostic_shift_nm":float(shifts[match]),"at_search_edge":bool(match in (0,len(shifts)-1)),
       "cases":rows,"transfer_to_fine_passed":bool(rows["20"]["bins_improved"]>=2 and rows["20"]["diagnostic_MAE_after_pp"]<rows["20"]["MAE_before_pp"]) if "20" in rows else None,
       "limits":"The reported original values retain their actual wavelengths. The diagnostic shift compares the same native powers with the independently filed vendor response at wavelength + shift. The supported interval precludes shifting the two endpoint bins."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--meshes",type=int,nargs="+",default=[40,20]);p.add_argument("--vendor-archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();out={"material_controls":material_control(a.data),"spectral_diagnostic":shape_shift(a.data,a.vendor_archive,a.meshes)}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

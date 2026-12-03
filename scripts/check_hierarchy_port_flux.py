"""Independent signed finite-aperture Poynting power from archived native six-component phasors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL=Path("docs/verification/hierarchy-port-flux-protocol.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def power(fields,dx):
    p=np.asarray(fields,dtype=np.complex128)
    if p.ndim!=5 or p.shape[:3]!=(3,6,1) or not np.isfinite(p).all():
        raise ValueError("A finite three-frequency, six-component transverse plane is required.")
    # The Ez detector site is common to both fields and both propagation directions.
    return .5*dx**2*(p[:,1]*p[:,5].conj()-p[:,2]*p[:,4].conj()).real.sum(axis=(1,2,3))


def controls(root,res):
    work=root/f"gpu-r{res}";plan=read(work/"run.json");summary=read(work/"report.json")
    guide=plan["model"]
    if plan["device"]!="gpu" or plan["resolution"]!=res or guide["aperture"]!=[2.,2.5]:
        raise ValueError("Native physical mesh or aperture differs from the preregistered measurement.")
    ports=guide["ports"];dx=1/res;waves=summary["wavelength_um"]; rows=[]
    with np.load(work/"arrays.npz",allow_pickle=False) as original:
        incident=original["incident"];guided=abs(original["s"])**2
    for i,src in enumerate(ports):
        name=src["name"]
        hashes={}
        for kind in ("reference","device"):
            mark=read(work/(name+"-"+kind+".json"))
            h=digest(work/(name+"-"+kind+".npz"))
            if mark["archive_sha256"]!=h or not mark["settled"]:
                raise ValueError("A physical aperture archive changed or its time window did not settle.")
            hashes[kind]=h
        with (np.load(work/(name+"-reference.npz"),allow_pickle=False) as ref,
              np.load(work/(name+"-device.npz"),allow_pickle=False) as device):
            baseline=ref["phasors_"+name].astype(np.complex128)
            input_flux=src["inward_sign"]*power(baseline,dx)
            output_flux=src["inward_sign"]*power(ref["phasors_straight_through"],dx)
            source_power=abs(incident[:,i])**2
            if np.any(input_flux<=0) or np.any(source_power<=0):
                raise ValueError("Measured straight power must point into the device at the input.")
            signed=[]
            for j,p in enumerate(ports):
                field=device["phasors_"+p["name"]].astype(np.complex128)
                if i==j:
                    field=field-baseline
                signed.append(-p["inward_sign"]*power(field,dx))
            net=np.asarray(signed).T
        for n,wavelength in enumerate(waves):
            entrance=float(input_flux[n]/source_power[n]);through=float(output_flux[n]/input_flux[n])
            collected=(net[n]/source_power[n]); fundamental=guided[n,:,i]
            rows.append(dict(wavelength_um=wavelength,input=name,native_field_sha256=hashes,straight_net_over_incident=entrance,
                straight_far_over_near=through,aperture_power_over_modal_incident=collected.tolist(),
                aperture_power_over_reference_net=(net[n]/input_flux[n]).tolist(),fundamental_power=fundamental.tolist(),
                finite_aperture_minus_fundamental=(collected-fundamental).tolist(),sum_guided=float(sum(fundamental)),
                sum_net_aperture_over_modal=float(sum(collected)),uncollected_relative_to_reference_net=float(1-net[n].sum()/input_flux[n]),
                passed_entrance=abs(entrance-1)<=.02,passed_through=abs(through-1)<=.02))
    return dict(protocol_sha256=digest(PROTOCOL),resolution=res,cell_area_um2=dx**2,
                mask_sha256=guide["physical_provenance"]["mask_sha256"],port_order=[p["name"] for p in ports],rows=rows,
                passed_entrance=sum(bool(r["passed_entrance"]) for r in rows),passed_through=sum(bool(r["passed_through"]) for r in rows),
                account="The outward component normal to each finite monitor is divided by the measured input. Additional modes, radiation, window and discretization affect the balance.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("resolution",type=int,choices=(16,20));p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(controls(a.root,a.resolution),allow_nan=False,separators=(",",":"))+"\n")

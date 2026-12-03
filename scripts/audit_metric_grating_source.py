"""Compare a measured nonuniform incident field with an independently sampled vector Gaussian or LP01."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import settings
from scripts.measure_finite_metric import sha
from scripts.qualify_finite_metric import widths


def overlaps(measured, electric, magnetic, weights):
    result={}
    for name, start, gold in (("electric",0,electric),("magnetic",3,magnetic)):
        v=measured[:,start:start+3].astype(np.complex128)
        gold=gold.astype(np.complex128)
        product=np.sum(gold.conj()*v*weights,axis=(1,2,3))
        denominator=np.sum(abs(gold)**2*weights,axis=(1,2,3))*np.sum(abs(v)**2*weights,axis=(1,2,3))
        result[name]=(abs(product)**2/denominator).tolist()
    return result


def audit(metadata, data):
    layout=metadata["geometry"]
    x,y=data["upper_x_edges_um"][:-1],data["upper_y_edges_um"][:-1]
    weights=widths(data["upper_x_edges_um"],True)[:,None]*widths(data["upper_y_edges_um"],True)[None,:]
    wave=data["wavelength_um"];z=metadata["upper_z_colocated_um"]
    measured=data["upper"][-1,...,0]
    if layout in ("compact","tidy3d"):
        import tidy3d as td
        m=settings(layout,12)
        def analytic(theta):
            g=td.GaussianBeamProfile(center=(m["beam_x"],0,m["source_z"]),size=(4*m["waist"],4*m["waist"],0),
                     freqs=td.C_0/wave,angle_theta=theta,pol_angle=np.pi/2,direction="-",waist_radius=m["waist"])
            result=[]
            for field in ("E","H"):
                vals=g.analytic_beam(x=x-m["beam_x"],y=y,z=np.array([z-m["source_z"]]),
                                     background_n=np.ones(len(wave),complex),field=field)
                result.append(vals[:,:,:,0,:].transpose(3,0,1,2))
            return result
        theta=np.deg2rad(m["angle_deg"]); e,h=analytic(theta)
        matched=overlaps(measured,e,h,weights)
        wrong=overlaps(measured,*analytic(0.),weights)
        note="Publicly specified downward Gaussian, TE polarization, physical waist, registered plane and tilt. Negative control places the beam at normal incidence."
    else:
        from scripts.metric_focusing_setup import parameters
        from scripts.lumerical_grating3d import lp01,fiber_radial_field
        m=parameters(layout);theta=np.deg2rad(m["angle_deg"])
        def lp_field(gamma, xc):
            e=np.zeros((len(wave),3,len(x),len(y)),complex);h=np.zeros_like(e)
            rho=np.hypot((x[:,None]-xc)*np.cos(gamma),y[None,:])
            for i,wl in enumerate(wave):
                u,w,n=lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],wl)
                amp=fiber_radial_field(rho/m["fiber_radius"],u,w)*np.exp(-2j*np.pi*n/wl*np.sin(gamma)*(x[:,None]-xc))
                e[i,1]=amp;h[i,0]=n*np.cos(gamma)*amp;h[i,2]=-n*np.sin(gamma)*amp
            return e,h
        center=m["beam_x"]+(z-m["source_z"])*np.tan(theta)
        matched=overlaps(measured,*lp_field(theta,center),weights)
        wrong=overlaps(measured,*lp_field(0.,center),weights)
        axis=m["fiber_center_x"]+z*np.tan(theta)
        matched["physical_fiber_axis"]=overlaps(measured,*lp_field(theta,axis),weights)
        note="Independent LP01 per wavelength, matched TFSF center advanced to the observed horizontal slice at 10 degrees. The reconstructed fiber-axis alternative and the normal-incidence negative are retained."
    return dict(geometry=layout,actual_z_um=z,raw_sha256=metadata["raw_sha256"],wavelength_um=wave.tolist(),
                matched_vector_overlap=matched,normal_incidence_negative=wrong,description=note,
                definition="Squared normalized complex E and H inner products on the recorded physical area; arbitrary amplitude and a global phase cancel separately per field. This measures beam shape, not delivered guide power.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    meta=json.loads(a.reference.read_bytes());f=a.reference.with_suffix(".npz")
    if meta["role"]!="reference" or sha(f)!=meta["raw_sha256"]:
        raise ValueError("Use an original measured reference and its matching fields.")
    with np.load(f,allow_pickle=False) as data:
        r=audit(meta,data)
    with a.output.open("x") as out:json.dump(r,out,indent=2,allow_nan=False);out.write("\n")

"""Compare the actual incoming Ansys E/H centroid, signed direction and finite LP01 capture."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import j0,j1,k0,k1

from scripts.lumerical_grating3d import fiber_radial_field,lp01,model
from scripts.measure_finite_metric import sha
from scripts.qualify_finite_metric import widths


def whole_power(radius,u,w):
    value=np.pi*radius**2*(j0(u)**2+j1(u)**2+(j0(u)/k0(w))**2*(k1(w)**2-k0(w)**2))
    def part(r):
        envelope=j0(u*r) if r<=1 else j0(u)*k0(w*r)/k0(w)
        return r*envelope**2
    integral=2*np.pi*radius**2*(quad(part,0,1,epsabs=1e-11)[0]+quad(part,1,np.inf,epsabs=1e-11)[0])
    np.testing.assert_allclose(value,integral,rtol=1e-9)
    return value


def analytic_capture(xedge,yedge,x0,m,wave,points):
    u,w,_=lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],wave)
    full=whole_power(m["fiber_radius"],u,w)
    theta=np.deg2rad(m["angle_deg"])
    nodes,weights=leggauss(points)
    def axis(edges):
        a,b=edges[0],edges[-1];return (a+b)/2+(b-a)*nodes/2,weights*(b-a)/2
    x,wx=axis(xedge);y,wy=axis(yedge)
    d=np.hypot((x[:,None]-x0)*np.cos(theta),y[None,:])/m["fiber_radius"]
    intensity=fiber_radial_field(d,u,w)**2
    captured=intensity*np.outer(wx,wy)*np.cos(theta)
    return float(captured.sum()/full),float((captured*x[:,None]).sum()/captured.sum())


def measure(receipt):
    meta=json.loads(receipt.read_bytes());archive=receipt.with_suffix(".npz")
    if meta["role"]!="reference" or meta["geometry"]!="lumerical" or sha(archive)!=meta["raw_sha256"]:
        raise ValueError("A matching full curved-grating reference is required")
    m=model(22);theta=np.deg2rad(m["angle_deg"]);z=meta["upper_z_colocated_um"]
    launch=m["beam_x"]+(z-m["source_z"])*np.tan(theta)
    material=m["fiber_center_x"]+z*np.tan(theta)
    with np.load(archive) as data:
        xedge,yedge=data["upper_x_edges_um"],data["upper_y_edges_um"]
        fields=data["upper"][-1,...,0].astype(np.complex128);waves=data["wavelength_um"]
    x,y=xedge[:-1],yedge[:-1];wx,wy=widths(xedge,True),widths(yedge,True)
    area=np.outer(wx,wy)
    rows=[]
    for wave,v in zip(waves,fields,strict=True):
        ex,ey,_,hx,hy,_=v
        intensity=-.5*(ex*hy.conj()-ey*hx.conj()).real
        pin=float((intensity*area).sum())
        if pin<=0:raise ValueError("Expected physically downward incident Poynting flux")
        center=(intensity*area*x[:,None]).sum()/pin
        opposite=float(np.maximum(-intensity,0).ravel()@area.ravel()/pin)
        product=ey[1:]*ey[:-1].conj();phase=np.angle(product)
        weight=abs(product)*np.outer(np.diff(x),wy)
        kx=float(np.sum(weight*phase/np.diff(x)[:,None])/weight.sum())
        u,w,neff=lp01(m["fiber_radius"],m["fiber_core_n"],m["fiber_clad_n"],wave)
        ideal=-2*np.pi*neff*np.sin(theta)/wave
        cap64,_=analytic_capture(xedge,yedge,launch,m,wave,64)
        cap128,ideal_center=analytic_capture(xedge,yedge,launch,m,wave,128)
        centered,_=analytic_capture(xedge,yedge,material,m,wave,128)
        rows.append({"wavelength_um":float(wave),"signed_flux_center_x_um":float(center),
           "analytic_aperture_centroid_x_um":ideal_center,"centroid_difference_um":float(center-ideal_center),
           "opposite_local_flux_fraction":opposite,"measured_signed_kx_rad_um":kx,"analytic_signed_kx_rad_um":float(ideal),
           "apparent_angle_deg":float(np.rad2deg(np.arcsin(-kx*wave/(2*np.pi*neff)))),
           "native_monitor_fraction_of_infinite_LP01":cap128,"capture_64_minus_128_nodes":cap64-cap128,
           "capture_if_centered_on_material_axis":centered})
    return {"reference_raw_sha256":meta["raw_sha256"],"mesh_nm":meta["local_tooth_nm"],
        "plane_z_um":z,"incident_physical_bounds_um":[xedge[[0,-1]].tolist(),yedge[[0,-1]].tolist()],
        "source_launch_x_um":m["beam_x"],"source_z_um":m["source_z"],"predicted_launch_ray_x_um":float(launch),
        "material_fiber_axis_x_um":float(material),"rows":rows,
        "scope":"Centroid from signed native normal Poynting flux. Direction uses power-weighted nearest-neighbor Ey phase increments. Capture uses the weak-guidance LP01 with independent radial integral and a horizontally cut tilted aperture; it is a source-area sensitivity only."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(measure(a.reference),indent=2)+"\n")

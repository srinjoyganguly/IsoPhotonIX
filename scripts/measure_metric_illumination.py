"""Compare finite physical monitor support to the nominal source square using independently integrated intensity."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from scripts.measure_finite_metric import sha
from scripts.qualify_finite_metric import widths


def check(meta,data):
    from scripts.calibrate_finite_grating import settings
    layout=meta["geometry"]
    if layout not in ("compact","tidy3d"):
        raise ValueError("This calculation concerns the air-side Gaussian benchmark.")
    import tidy3d as td
    m=settings(layout,12);wave=data["wavelength_um"];z=meta["upper_z_colocated_um"]
    g=td.GaussianBeamProfile(center=(m["beam_x"],0,m["source_z"]),size=(4*m["waist"],4*m["waist"],0),
             freqs=td.C_0/wave,angle_theta=np.deg2rad(m["angle_deg"]),pol_angle=np.pi/2,direction="-",waist_radius=m["waist"])
    def integrate(x,y,wx,wy):
        em=[g.analytic_beam(x=x-m["beam_x"],y=y,z=np.array([z-m["source_z"]]),background_n=np.ones(len(wave),complex),
                              field=k)[:,:,:,0,:].transpose(3,0,1,2) for k in ("E","H")]
        e,h=em;pin=.5*np.real(e[:,1]*h[:,0].conj()-e[:,0]*h[:,1].conj())
        return np.einsum("fij,i,j->f",pin,wx,wy)
    x=data["upper_x_edges_um"];y=data["upper_y_edges_um"]
    wx=widths(x,True);wy=widths(y,True)
    measured=integrate(x[:-1],y[:-1],wx,wy)
    def quadrature(lo,hi,n):
        p,w=leggauss(n);return .5*(hi+lo)+.5*(hi-lo)*p,.5*(hi-lo)*w
    def box(bounds,n):
        u,wu=quadrature(*bounds[0],n);v,wv=quadrature(*bounds[1],n)
        return integrate(u,v,wu,wv)
    half=2*m["waist"]
    nominal=((m["beam_x"]-half,m["beam_x"]+half),(-half,half))
    bounds=((float(x[0]),float(x[-1])),(float(y[0]),float(y[-1])))
    a,b=box(nominal,32),box(nominal,64)
    f=box(bounds,64)
    return dict(source_sha256=meta["raw_sha256"],wavelength_um=wave.tolist(),z_um=z,
                nominal_square_um=nominal,native_measured_bounds_um=bounds,
                analytic_native_monitor_to_nominal_flux=(f/b).tolist(),
                native_sample_weights_minus_continuous_relative=(measured/f-1).tolist(),
                nominal_32_to_64_point_quadrature_relative=(a/b-1).tolist(),
                scope="Independent Tidy3D analytic vector Gaussian integrated on the measured finite rectangle and the nominal 4-waist square. Does not change the original native incident normalization or assume how commercial source absorption is normalized.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    m=json.loads(a.reference.read_bytes());raw=a.reference.with_suffix(".npz")
    if m["role"]!="reference" or sha(raw)!=m["raw_sha256"]:raise ValueError("Use an original measured incident archive.")
    with np.load(raw,allow_pickle=False) as data:r=check(m,data)
    with a.output.open("x") as fp:json.dump(r,fp,indent=2,allow_nan=False);fp.write("\n")
    print(r["analytic_native_monitor_to_nominal_flux"],r["nominal_32_to_64_point_quadrature_relative"])

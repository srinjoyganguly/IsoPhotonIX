"""Resolve the incident downward Gaussian phase on its measured nonuniform physical aperture."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from scripts.grating_angular_spectrum import angular_components


def anchor(fields,x,y,wavelength,beam_x,spacing):
    axes=[axis[0]+spacing*np.arange(int(np.floor((axis[-1]-axis[0])/spacing))+1) for axis in (x,y)]
    u,v=np.meshgrid(*axes,indexing="ij")
    mapped=RegularGridInterpolator((x,y),fields.transpose(2,3,0,1),bounds_error=True)((u,v)).transpose(2,3,0,1)
    es,et,_,tx,ty,prop,*_=angular_components(mapped,spacing,wavelength,upward=False)
    downward=np.fft.ifft2(np.where(prop,es*tx+et*ty,0.),axes=(-2,-1))
    on_axis=RegularGridInterpolator(tuple(axes),downward.transpose(1,2,0))([[beam_x,0.]])[0]
    if np.any(abs(on_axis)<.02*np.max(abs(downward),axis=(1,2))):
        raise ValueError("Incoming Gaussian Ey has insufficient amplitude on the physical phase anchor.")
    return on_axis/abs(on_axis)


def signs(pair,obs,beam_x):
    mr,r=pair["reference"]; md,_=pair["device"]
    if abs(mr["upper_z_colocated_um"]-.93)>1e-12:
        raise ValueError("Incident phase requires the physically registered 0.930 micrometre sample.")
    x,y=r["upper_x_edges_um"][:-1],r["upper_y_edges_um"][:-1]
    field=r["upper"][-1,...,0]
    wave=r["wavelength_um"]
    coarse=anchor(field,x,y,wave,beam_x,.080)
    fine=anchor(field,x,y,wave,beam_x,.040)
    residual=np.angle(fine*coarse.conj())
    return obs["s11"]/fine**2,obs["s21"]/fine,dict(
        input_plane_z_um=mr["upper_z_colocated_um"],source_x_um=beam_x,source_y_um=0.,output_plane_x_um=md["output_x_lower_edge_um"],
        gauge_real=fine.real.tolist(),gauge_imag=fine.imag.tolist(),resampling_pitch_um=[.080,.040],
        resampling_delta_rad=residual.tolist(),phase_anchor_qualified=(abs(residual)<=.01).tolist(),
        convention="Positive downward propagating Gaussian Ey at the canonical physical beam anchor. Native E/H sampled on the exact plane, independently interpolated at two physical pitches for angular decomposition. S11 uses the reciprocal beam and twice the incoming phase; S21 uses one incoming phase.")

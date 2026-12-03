"""Reproject a recorded curved-grating field onto the originating public Ansys strip mode."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from scripts.compare_grating_port_basis import project_basis
from scripts.qualify_finite_metric import native_pair, sdk_basis, spectral, widths


def evaluate(data,project,geometry,mesh,stage,device):
    vendor,axes,fields=project_basis(project)
    pair=native_pair(data,geometry,mesh,device,stage,"mirror-y")
    md,d=pair["device"];basis,neff=sdk_basis(d,geometry);native=spectral(pair,basis)
    wave=d["wavelength_um"];i=int(np.argmin(abs(wave-vendor["wavelength_um"])))
    if abs(wave[i]-vendor["wavelength_um"])>.002 or not vendor["stored_mode_valid_flags"]["guide"]:
        raise ValueError("The nearest recorded wavelength or filed strip mode is unsuitable.")
    func=RegularGridInterpolator(axes,fields.transpose(2,3,0,1),bounds_error=False,fill_value=0.)
    y=d["port_y_edges_um"];z=d["port_z_edges_um"]
    yy,zz=np.meshgrid(y[:-1],(z[1:]+z[:-1])/2,indexing="ij")
    weight=widths(y,True)[:,None]*widths(z,False)[None,:]
    local=basis[0,i,1];anchor=func([[0.,.11]])[0,0,1]
    if abs(anchor)<.2*abs(fields[0,1]).max():raise ValueError("Filed Ey phase anchor is unresolved.")
    mode=func((yy,zz)).transpose(2,3,0,1)*np.exp(-1j*np.angle(anchor))
    def overlap(j):
        other=mode[0,j]
        return float(abs(np.sum(weight*local.conj()*other))**2/(np.sum(weight*abs(local)**2)*np.sum(weight*abs(other)**2)))
    other=basis.copy();other[:,i]=mode
    filed=spectral(pair,other)
    s21=native["s21"][-1,i];alt=filed["s21"][-1,i]
    checked=dict(nearest_wavelength_um=float(wave[i]),filed_wavelength_um=vendor["wavelength_um"],
                 calculated_neff_at_filed_wavelength=float(np.interp(vendor["wavelength_um"],wave,neff)),
                 filed_neff=vendor["guide_neff"],filed_positive_guide_valid=vendor["stored_mode_valid_flags"]["guide"],
                 filed_fiber_absolute_gauge_valid=vendor["stored_mode_valid_flags"]["fiber"],
                 squared_area_weighted_Ey_overlap=overlap(1),orthogonal_Ex_negative_overlap=overlap(0),
                 native_guide_power=float(abs(s21)**2),filed_receiver_guide_power=float(abs(alt)**2),
                 change_pp=float(100*(abs(alt)**2-abs(s21)**2)),guide_phase_difference_rad=float(np.angle(alt*s21.conj())),
                 native_S21=[float(s21.real),float(s21.imag)],filed_receiver_S21=[float(alt.real),float(alt.imag)])
    return dict(scope="The same native six measured fields are reprojected. The archived, valid Ansys guide mode frequency is 1.613 nm from the closest FDTD output; its single-frequency profile does not supply a broadband vendor phase reference.",
                geometry=geometry,mesh_nm=mesh,project_sha256=vendor["project_sha256"],
                source_archive_sha256=md["raw_sha256"],receiver_gauge="Real positive central strip Ey at y=0,z=0.11 micrometres.",comparison=checked)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path);p.add_argument("--project",type=Path,required=True)
    p.add_argument("--geometry",choices=("ansys-compact","lumerical"),required=True);p.add_argument("--mesh-nm",type=int,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();full=a.geometry=="lumerical";r=evaluate(a.data,a.project,a.geometry,a.mesh_nm,"run" if full else "smoke","gpu" if full else "cpu")
    with a.output.open("x") as fp:json.dump(r,fp,indent=2,allow_nan=False);fp.write("\n")
    print(r["comparison"])

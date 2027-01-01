"""Compare the measured centerline phasor advance to the native negative-x port mode."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes

from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes
from scripts.qualify_fiber_apertures import ROOT, sha

PROTOCOL=ROOT/'docs/verification/finite-fiber-axial-port-protocol.json'
OFFSETS=np.array([-.30,-.15,0.,.15,.30])


def residual(phasor, reference, x, origin, beta):
    """Return phase left after moving a negative-x phasor to the native output plane."""
    return np.angle(phasor / reference * np.exp(1j*beta*(x-origin)))


def measure(receipt, cache):
    report=json.loads(required_report_bytes(receipt))
    local=receipt.parent/report.get('arrays_file','arrays.npz')
    archive=local if local.is_file() else cache/(report['arrays_sha256']+'.npz')
    if not report['passed'] or sha(archive)!=report['arrays_sha256']:
        raise ValueError('Expected a measured intact finite-grating archive.')
    m=report['settings']
    mesh=m['resolution'];dx=1/mesh
    if m['geometry']=='lumerical':
        guide_end=-m['radius']; target=m['output_x'];center=.05
    elif m['geometry']=='tidy3d':
        guide_end=-m['taper']; target=guide_end-m['buffer']/2;center=m['height']/2
    else:
        raise ValueError('Expected a published finite-width device.')
    with np.load(archive,allow_pickle=False) as raw:
        band=int(np.flatnonzero(raw['dev_wavelength_um']==1.55).item())
        stage=report['stages']['device']
        pml=stage['pml_cells']
        gx,gy,gz=(raw['dev_grid_'+k+'_um'] for k in 'xyz')
        x=gx[pml:-pml]-.5*dx
        center_plane=raw['dev_center_fields']
        local_plane=raw['dev_output'][band,:,0]
        ny,nz=local_plane.shape[-2:]
        sy=(len(gy)-ny)//2
        iy=len(gy)//2-sy
        np.testing.assert_allclose(gy[sy+iy]-.5*dx,0,rtol=0,atol=1e-12)
        sz=int(np.argmin(abs(gz-(center-nz*dx/2+dx/2))))
        z0=sz-pml
        if z0<0 or z0+nz>center_plane.shape[-1]:
            raise ValueError('The independently recorded central slice excludes part of the output aperture.')
        original_x=stage['output_plane_x_um']-.5*dx
        ix0=int(np.argmin(abs(x-original_x)))
        np.testing.assert_allclose(x[ix0],original_x,rtol=0,atol=1e-12)
        raw_line=local_plane[:,iy,:]
        independent=center_plane[:,ix0,z0:z0+nz]
        difference=float(np.linalg.norm(raw_line-independent)/np.linalg.norm(raw_line))
        # Report contributions without rotating or rescaling either detector.
        norm=np.linalg.norm(raw_line)
        differences=np.linalg.norm(raw_line-independent,axis=1)/norm
        ratio=np.vdot(raw_line,independent)/np.vdot(raw_line,raw_line)
        plane_indices=[int(np.argmin(abs(x-(target+delta)))) for delta in OFFSETS]
        planes=x[plane_indices]
        if np.any(abs(planes-target-OFFSETS)>dx/2+1e-10) or np.any(planes+.5*dx>=guide_end):
            raise ValueError('A chosen sample leaves the registered uniform physical strip.')
        record=dict(geometry=m['geometry'],material=m.get('grating_material_model','volume-average'),mesh=mesh,
                    arrays_sha256=report['arrays_sha256'],wavelength_um=1.55,native_output_x_um=original_x,
                    published_output_x_um=target,sampled_x_um=planes.tolist(),actual_uniform_guide_end_um=guide_end,
                    double_detector_relative_l2=difference,detector_match=difference<=2e-5,
                    component_difference_over_full_norm=dict(zip(('Ex','Ey','Ez','Hx','Hy','Hz'),map(float,differences))),
                    projected_phase_difference_rad=float(np.angle(ratio)),projected_amplitude_ratio=float(abs(ratio)),
                    center_y_um=0.,sampled_z_um=[float(gz[sz]),float(gz[sz+nz-1])])
        if not record['detector_match']:
            return dict(record,phase_residual_rad=None,line_amplitude_ratio=None,phase_check=None,amplitude_check=None)
        me=raw['dev_mode_e'][band:band+1,:,iy:iy+1,:];mh=raw['dev_mode_h'][band:band+1,:,iy:iy+1,:]
        def extract(fields):
            phasor,_=modal_amplitudes(fields[None,:,None,:],me,mh,dx*dx)
            return phasor[0,1]
        local_amplitude=extract(raw_line)
        negative=np.array([extract(center_plane[:,i,z0:z0+nz]) for i in plane_indices])
        nmode=float(raw['dev_mode_neff'][band].real)
        phases=residual(negative,local_amplitude,planes,original_x,2*np.pi*nmode/1.55)
        ratios=abs(negative/local_amplitude)
        return dict(record,native_effective_index=nmode,phase_residual_rad=phases.tolist(),line_amplitude_ratio=ratios.tolist(),
                    phase_check=bool(np.all(abs(phases)<=.1)),amplitude_check=bool(np.all(abs(ratios-1)<=.05)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('receipts',type=Path,nargs='+')
    cli.add_argument('--cache',type=Path,default=ROOT/'datasets/calibration-arrays')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    x=np.array([-.4,-.1,.2]);k=7.7;origin=.15
    np.testing.assert_allclose(residual(np.exp(-1j*k*x),np.exp(-1j*k*origin),x,origin,k),0.,rtol=0,atol=1e-14)
    result=dict(protocol_sha256=sha(PROTOCOL),requested_offsets_um=OFFSETS.tolist(),
                scope='Center-y line only. Ratios and propagation phase use the negative-x native mode. Total port power away from the native output plane is undetermined.',
                cases=[measure(p,args.cache) for p in args.receipts])
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')

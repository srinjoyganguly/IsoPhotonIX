"""Acquire an OpticStudio tutorial's 355 nm free Gaussian and check Tidy3D's published analytic source field."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from qualify_fabricated_circuit import ROOT,load,save,sha


def run(cli,state):
    protocol=ROOT/'docs/verification/scalar-wave-vendor-protocol.json'
    if sha(protocol)!='674de48cb6e9fd8852faebdea2225d87f046e565ad2aff17093a643d189b4585':
        raise ValueError('Supplementary external controls changed.')
    p=load(protocol);cfg=p['solver'];inp=p['published_input'];reported=p['published_rounded_observables'];gates=p['gates']
    state.mkdir(exist_ok=True,parents=True)
    records=[];final=[]
    for n in cfg['axis_density_each']:
        project=state/f'project-{n}.json';directory=state/f'r{n}'
        if not project.exists():
            with tempfile.TemporaryDirectory() as scratch:
                starter=Path(scratch)/'beam.json'
                subprocess.run([cli,'wave','example','gaussian','--device','cpu','-o',starter],check=True)
                doc=load(starter)
            doc['name']=f'355 nm Gaussian external control — {n} samples'
            doc['geometry']['domain'].update(x=96.,y=96.,z=1000.)
            row=doc['studies'][0]['settings']
            row.update(wavelength_um=inp['vacuum_wavelength_um'],waist_um=inp['beam_waist_radius_um'],
                       points_x=n,points_y=n,distances_um=cfg['distances_um'],padding_factor=2)
            save(project,doc)
        if not (directory/'metadata.json').is_file():
            subprocess.run([cli,'run',project,'--study','wave-1','--output',directory],check=True)
        output=subprocess.run([cli,'wave','plane',directory,'--index','4','--samples','32'],capture_output=True,check=True)
        preview=json.loads(output.stdout);m=load(directory/'metadata.json')
        assert m['actual_device']=='CPU / NumPy' and preview['actual_device']==m['actual_device']
        with np.load(directory/'arrays.npz') as f:
            u=f['field_complex'];x,y=np.meshgrid(f['x_um'],f['y_um']);z=f['distance_um']
            w0=inp['beam_waist_radius_um'];k=2*np.pi/inp['vacuum_wavelength_um'];zr=w0*w0*k/2.
            wxy=np.array([b['second_moment_radius_xy_um'] for b in m['planes']])
            slope=np.sum(z[:,None]**2*((wxy/wxy[0])**2-1),axis=0)/sum(z**4)
            zfit=1/np.sqrt(slope);div=1000*wxy[0]/zfit
            sample=[];r2=x*x+y*y
            for zz,native in zip(z,u,strict=True):
                w=w0*np.hypot(1.,zz/zr);inv_R=zz/(zz*zz+zr*zr);gouy=np.arctan(zz/zr)
                ref=w0/w*np.exp(-r2/w**2)*np.exp(1j*(k*zz+.5*k*inv_R*r2-gouy))
                peak=np.max(abs(ref));eligible=abs(ref)>.1*peak
                sample.append({'z_um':float(zz),'eligible_phase_samples':int(eligible.sum()),
                   'max_complex_error_relative_to_plane_peak':float(np.max(abs(ref-native))/peak),
                   'max_wrapped_phase_difference_rad':float(np.max(abs(np.angle(native[eligible]*ref[eligible].conj()))))})
            final.append(u[-1].copy())
            tests={'measured_radius_moments':all(r['moments_qualified'] for r in m['planes']),
                'rayleigh_length':bool(np.all(abs(zfit/reported['rayleigh_range_um']-1)<=gates['maximum_relative_rayleigh_range_and_divergence'])),
                'far_field_slope':bool(np.all(abs(div/reported['divergence_mrad']-1)<=gates['maximum_relative_rayleigh_range_and_divergence'])),
                'tidy3d_source_amplitude':max(v['max_complex_error_relative_to_plane_peak'] for v in sample)<=gates['maximum_complex_error_relative_to_peak'],
                'tidy3d_eligible_source_phase':max(v['max_wrapped_phase_difference_rad'] for v in sample)<=gates['maximum_wrapped_phase_difference_on_eligible_points_rad']}
            records.append({'samples_xy':[n,n],'project_sha256':sha(project),'arrays_sha256':sha(directory/'arrays.npz'),
                'target':m['actual_device'],'native_versions':m['versions'],'native_seconds':m['total_seconds'],
                'widths_at_recorded_z_xy_um':wxy.tolist(),'fitted_rayleigh_range_xy_um':zfit.tolist(),
                'extrapolated_divergence_xy_mrad':div.tolist(),'tidy3d_source_analytical_profile':sample,'gates':tests})
    mesh=float(np.max(abs(final[0]-final[1][::2,::2]))/np.max(abs(final[0])))
    return {'schema':'isophotonix-scalar-external-gaussian','version':1,'protocol_sha256':sha(protocol),
        'reference_scope':p['scope'],'sources':p['references'],'published_observables':reported,'archives':records,
        'normalized_complex_mesh_difference':mesh,'passed':all(all(r['gates'].values()) for r in records) and mesh<=gates['maximum_absolute_mesh_change_in_relative_to_peak_final_field']}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cli',required=True,type=Path)
    ap.add_argument('--state',required=True,type=Path);ap.add_argument('--receipt',required=True,type=Path)
    args=ap.parse_args();save(args.receipt,run(str(args.cli.resolve()),args.state.resolve()))

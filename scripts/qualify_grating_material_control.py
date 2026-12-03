"""Verify identical incident illumination, receiver and planes for a fixed-mesh intervention."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from scripts.qualify_fiber_apertures import ROOT, sha


def inspect(baseline, control, cache):
    with ExitStack() as files:
        reports=[]; archives=[]
        for path in (baseline,control):
            report=json.loads(path.read_text())
            archive=path.parent/report.get('arrays_file','arrays.npz')
            if not archive.is_file():
                archive=cache/(report['arrays_sha256']+'.npz')
            if sha(archive)!=report['arrays_sha256'] or not report['passed'] or report['actual_device']!='cuda:0':
                raise ValueError('Expected an intact qualified native Maxwell receipt.')
            reports.append(report)
            archives.append(files.enter_context(np.load(archive,allow_pickle=False)))
        a,b=reports
        if any(a['settings'][k]!=b['settings'][k] for k in ('geometry','resolution','period','teeth','height','etch','angle_deg','waist')):
            raise ValueError('Require identical optical geometry, source and mesh.')
        s,t=(r['settings'].get('grating_material_model','volume-average') for r in reports)
        if (s,t) not in (('volume-average','residual-depth-only'),('residual-depth-only','residual-and-tooth-depth')):
            raise ValueError('Expected a preregistered fixed-source vertical material intervention.')
        x,y=archives
        exact={}
        for key in ('ref_source_E','ref_source_H','ref_source_time_offset_E','ref_source_time_offset_H',
                    'ref_grid_x_um','ref_grid_y_um','ref_grid_z_um','ref_wavelength_um',
                    'dev_upper_x_um','dev_upper_y_um','dev_grid_x_um','dev_grid_y_um','dev_grid_z_um'):
            exact[key]=bool(np.array_equal(x[key],y[key]))
        planes=all(a['stages'][role][k]==b['stages'][role][k] for role in ('reference','device')
                   for k in ('sample_plane_z_um','output_plane_x_um'))
        modes={}
        for key in ('dev_mode_e','dev_mode_h','dev_mode_neff'):
            ref,trial=x[key],y[key]
            axes=tuple(range(1,ref.ndim))
            modes[key]=(np.sqrt(np.sum(abs(trial-ref)**2,axis=axes))/np.sqrt(np.sum(abs(ref)**2,axis=axes))).tolist()
        difference=(y['ref_upper']-x['ref_upper']).reshape(len(x['ref_wavelength_um']),-1)
        relative=np.linalg.norm(difference,axis=1)/np.linalg.norm(x['ref_upper'].reshape(difference.shape),axis=1)
        if np.max(relative)>.000001 or max(max(v) for v in modes.values())>.000001 or not (planes and all(exact.values())):
            raise ValueError('The illumination, physical plane or receiver changed. Withhold causal attribution.')
        if a['stages']['device']['electric_component_permittivity_sha256']==b['stages']['device']['electric_component_permittivity_sha256']:
            raise ValueError('The material arrays are identical; no intervention took place.')
        return dict(baseline_arrays_sha256=a['arrays_sha256'],control_arrays_sha256=b['arrays_sha256'],
                    models=[s,t],resolution=a['settings']['resolution'],port_planes_exact=planes,
                    exact_arrays=exact,incident_relative_EH_L2=relative.tolist(),mode_relative_l2=modes,
                    wavelength_um=x['ref_wavelength_um'].tolist(),
                    native_power_delta_pp=(100*(y['coupling']-x['coupling'])).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('control',type=Path)
    parser.add_argument('--cache',type=Path,default=ROOT/'datasets/calibration-arrays')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    proof=inspect(args.baseline,args.control,args.cache)
    with args.output.open('x') as stream:
        json.dump(proof,stream,indent=2,allow_nan=False)
        stream.write('\n')

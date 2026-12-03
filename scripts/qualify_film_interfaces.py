"""Acquire and compare preregistered tangential-film control meshes. Original acquired files are retained."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.film_results import validate_arrays
from backend.geometry_draft import evaluate_material
from backend.material_fit import example_table,film_from_fit
from scripts.qualify_material_fit import compare


def acquire(directory):
    from backend.project import canonical_bytes
    directory.mkdir(exist_ok=True,parents=True)
    if not os.environ.get('MEEP_PYTHON'):
        raise ValueError('Select the registered native Meep CPU interpreter with MEEP_PYTHON.')
    table=example_table()
    rows=[]
    for method,weight in [('fixed-dictionary','absolute'),('continuous-variable-projection','absolute-and-relative')]:
        for sampling in ('native-block','tangential-cell-average'):
            if method.startswith('continuous') and sampling=='native-block':
                continue # The original independent native-block pair is stored in measured-material-refined-film.json.
            for resolution in ((128,256) if method.startswith('continuous') else (128,160,256,320)):
                tag=f'{method}-{sampling}-r{resolution}'
                project=film_from_fit({'table':table,'method':method,'weighting':weight},resolution=resolution,
                    wavelengths=(.81,.95),allow_failed_fit=True,interface_sampling=sampling)
                path=directory/(tag+'.json');out=directory/tag
                if path.exists() and path.read_bytes()!=canonical_bytes(project.model_dump()):
                    raise ValueError('Recorded control differs from current physical project: '+tag)
                if not path.exists():
                    path.write_bytes(canonical_bytes(project.model_dump()))
                if not (out/'metadata.json').is_file():
                    # Failed/incomplete acquisitions are preserved; use a fresh parent to retry.
                    with (directory/(tag+'.log')).open('x') as stream:
                        subprocess.run([sys.executable,str(ROOT/'scripts/run_simulation.py'),str(path),'--output',str(out)],
                                       cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
                meta=json.loads((out/'metadata.json').read_bytes());cfg=meta['config']
                assert cfg==project.compile().model_dump() and meta['actual_device'].lower()=='cpu'
                assert meta['interface_sampling']==sampling
                a=validate_arrays(out,cfg);assert a['valid_bin'].all()
                waves=a['wavelength_um']; mat=cfg['geometry']['materials'][0]
                values=[evaluate_material(mat,float(w)) for w in waves]
                narr,karr=(np.interp(waves,table['wavelength_um'],table[k]) for k in ('n','k'))
                obs=compare(waves,narr,karr,a,.35)
                model=compare(waves,np.array([p['n'] for p in values]),np.array([p['k'] for p in values]),a,.35)
                row=dict(method=method,sampling=sampling,resolution=resolution,grid_cells=meta['grid_cells'],steps=meta['time_steps'],
                         native_seconds=meta['total_seconds'],device=meta['actual_device'],native_versions=meta['versions'],
                         configuration_sha256=hashlib.sha256(canonical_bytes(cfg)).hexdigest(),
                         array_sha256=hashlib.sha256((out/'arrays.npz').read_bytes()).hexdigest(),
                         source_errors=obs['errors'],source_gates=obs['checks'],fitted_errors=model['errors'],fitted_gates=model['checks'],
                         native_R=a['R'].tolist(),native_T=a['T'].tolist(),native_A=a['A'].tolist(),
                         maximum_dft_drift=float(a['drift'].max()))
                rows.append(row);print(tag,obs['errors'],flush=True)
    fixed=[r for r in rows if r['method']=='fixed-dictionary']
    ratio={}
    for res in (128,256):
        options={r['sampling']:r for r in fixed if r['resolution']==res}
        ratio[str(res)]=options['tangential-cell-average']['fitted_errors']['max_complex']/options['native-block']['fitted_errors']['max_complex']
    finest=[r for r in fixed if r['resolution'] in (256,320) and r['sampling']=='tangential-cell-average']
    protocol=ROOT/'docs/verification/material-film-interface-protocol.json'
    return {'schema':'isophotonix-tangential-film-interface-v1','protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
            'physical_thickness_um':.35,'source_table':table['source'],'wavelength_um':waves.tolist(),'cases':rows,
            'fixed_complex_error_ratio_to_native_block':ratio,'registered_controls_passed':all(f<.5 for f in ratio.values()) and
             len(finest)==2 and all(all(r['source_gates'].values()) for r in finest)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    args=p.parse_args();report=acquire(args.directory);args.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

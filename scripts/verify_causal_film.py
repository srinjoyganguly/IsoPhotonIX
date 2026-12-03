"""Measure or audit the preregistered passive Lorentz film; the production app remains stopped."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
PROTOCOL=ROOT/'docs/verification/causal-film-protocol.json'


def acquire(state,protocol_path,*,heat=False,weak=False):
    from backend.runtime import interpreter
    worker=interpreter('meep','cpu');os.environ['MEEP_PYTHON']=str(worker)
    os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from fastapi.testclient import TestClient
    from backend.app import app,manager
    if manager.directory.resolve()!=state/'runs':raise ValueError('Run store binding mismatch.')
    state.mkdir(exist_ok=True,parents=True)
    protocol=json.loads(protocol_path.read_bytes())
    registration=state/protocol_path.name
    if registration.exists():
        if registration.read_bytes()!=protocol_path.read_bytes():raise ValueError('Protocol changed.')
    else:registration.write_bytes(protocol_path.read_bytes())
    with TestClient(app) as client:
        meshes=[protocol['physical_controls'][1]['resolution']] if weak else (
            protocol['optical']['mesh_cells_per_um'] if heat else protocol['resolutions'])
        example='film-heat' if heat else 'causal-film'
        for res in meshes:
            project=client.get('/api/materials/'+example+'/example').json()
            project['studies'][0]['settings']['resolution']=res
            if weak:
                from backend.geometry_draft import evaluate_material
                geometry=project['geometry'];material=geometry['materials'][0]
                material['poles'][0]['delta_epsilon']=protocol['physical_controls'][1]['oscillator_strength']
                geometry['objects'][0]['refractive_index']=evaluate_material(material,material['reference_wavelength_um'])['n']
            step=state/(f'weak-r{res}.json' if weak else f'r{res}.json')
            if step.exists():job=json.loads(step.read_bytes())['job']
            else:
                r=client.post('/api/projects/film-1/jobs',json=project);r.raise_for_status()
                job=r.json()['id'];step.write_text(json.dumps({'job':job,'resolution':res}))
            print('Meep CPU r',res,job,flush=True)
            for _ in range(600):
                status=client.get('/api/jobs/'+job).json()
                if status['status']=='completed':break
                if status['status'] not in ('queued','running'):raise RuntimeError(status['error'])
                time.sleep(1)
            else:
                client.post('/api/jobs/'+job+'/cancel').raise_for_status()
                raise TimeoutError('Causal film timed out.')
            r=client.get('/api/jobs/'+job+'/causal-film');r.raise_for_status()
            outcome=r.json();print('valid',sum(outcome['valid_bin']),'/',len(outcome['valid_bin']),flush=True)


def analyze(state,receipt):
    from backend.film_results import film_response
    protocol=json.loads(PROTOCOL.read_bytes())
    extra=ROOT/'docs/verification/causal-film-refinement-protocol.json'
    results=[]
    for res in sorted(protocol['resolutions']+json.loads(extra.read_bytes())['resolutions']):
        job=json.loads((state/f'r{res}.json').read_bytes())['job']
        folder=state/'runs'/job
        record=film_response(folder);meta=record['metadata'];native,analytic=record['measured'],record['analytic']
        waves=np.asarray(record['wavelength_um']);raw={}
        for data,key in ((native,'native'),(analytic,'analytic')):
            raw[key]={p:np.array(data[p+'_real'])+1j*np.array(data[p+'_imag']) for p in ('r','t')}
        # Independent Fresnel reflection summation using the preregistered susceptibility, without the transfer helper.
        eps=2.25+.8*.81**2/(.81**2-(1/waves)**2-1j*.06/waves)
        nk=np.sqrt(eps);q=np.exp(2j*np.pi*nk*.5/waves);r01=(1-nk)/(1+nk)
        denom=1-r01**2*q**2
        independent={'r':r01*(1-q*q)/denom,'t':(1-r01**2)*q/denom}
        error={k:float(np.max(abs(np.array(native[k])-np.array(analytic[k])))) for k in ('R','T','A')}
        error['complex_r_t']=max(float(np.max(abs(raw['native'][p]-raw['analytic'][p]))) for p in ('r','t'))
        error['phase_r_t_rad']=max(float(np.max(abs(np.angle(raw['native'][p]*raw['analytic'][p].conj()))[
                (abs(raw['native'][p])**2>.01)&(abs(raw['analytic'][p])**2>.01)])) for p in ('r','t'))
        error['independent_analytic']=max(float(np.max(abs(independent[p]-raw['analytic'][p]))) for p in ('r','t'))
        error['independent_flux_vs_amplitude']=max(float(np.max(abs(np.array(native[k])-native['flux_'+k]))) for k in ('R','T'))
        def sha(file):return hashlib.sha256((folder/file).read_bytes()).hexdigest()
        results.append({'resolution':res,'face_position_mod_cell':float((.25*res)%1),'job':job,'grid_cells':meta['grid_cells'],
          'steps_per_stage':meta['time_steps'],'valid_bins':sum(record['valid_bin']),'max_dft_drift':max(record['dft_drift']),
          'native_cpu_seconds':meta['total_seconds'],'stage_records':meta['stage_records'],'versions':meta['versions'],
          'errors':error,'sha256':{k:sha(k) for k in ('config.json','project.json','metadata.json','implementation.zip','arrays.npz')},
          'wavelength_um':waves.tolist(),'measured':native,'analytical':analytic})
    def qualification(meshes):
        selected=[v for v in results if v['resolution'] in meshes]
        coarse=selected[0]['errors'];fine=selected[-1]['errors'];lim=protocol['acceptance']
        return {'all_bins_valid':all(v['valid_bins']==9 for v in selected),
                'settling':all(v['max_dft_drift']<=lim['dft_change_relative_to_reference_left_and_right'] for v in selected),
                'complex':fine['complex_r_t']<=lim['fine_max_abs_complex_r_t'],
                'powers':max(fine['R'],fine['T'])<=lim['fine_max_abs_power_R_T'],
                'absorption':fine['A']<=lim['fine_max_abs_absorptance'],
                'phase':fine['phase_r_t_rad']<=lim['fine_max_abs_principal_phase_rad_for_power_over_01'],
                'coarse_to_fine':all(fine[k]<coarse[k] for k in ('R','T','A','complex_r_t','phase_r_t_rad')),
                'analytical':all(v['errors']['independent_analytic']<lim['independent_analytic_complex_agreement'] for v in selected)}
    primary=qualification(protocol['resolutions']);supplement=qualification([64,96,128,192])
    report={'schema':'isophotonix-causal-film-qualification-v1','protocol_sha256':hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            'refinement_protocol_sha256':hashlib.sha256(extra.read_bytes()).hexdigest(),'primary_gates_r64':primary,'supplemental_gates_r192':supplement,
            'results':results,'scope':'Simulated single homogeneous isotropic film in vacuum, normal incidence, synthetic causal oscillator. Source and film are separate broadband Meep runs.'}
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    return report


def replay(state,receipt,notebook_python,*,case='film',marker=None):
    if case not in ('film','layout','heat','dbr','laser','uniaxial','etched-profile','fdtdx-lorentz'):raise ValueError('Unknown causal replay benchmark.')
    marker=marker or {'etched-profile':'a15-r24.json','uniaxial':'guide-r24.json','layout':'guide-r24.json','dbr':'cavity.json','laser':'current-2.json'}.get(case,'r192.json')
    import subprocess,tempfile
    from backend.runtime import interpreter
    from fastapi.testclient import TestClient
    os.environ['MEEP_PYTHON']=str(interpreter('meep','cpu'));os.environ['ISOPHOTONIX_DATA_DIR']=str(state)
    from backend.app import app
    job=json.loads((state/marker).read_bytes())['job'];folder=state/'runs'/job
    with TestClient(app) as c:
        response=c.get('/api/jobs/'+job+'/reproduce');response.raise_for_status();archive=response.content
        download=c.get('/api/jobs/'+job+'/export');download.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(download.content)) as raw:
            if raw.read('arrays.npz')!=(folder/'arrays.npz').read_bytes():raise ValueError('Native result export did not retain original arrays.')
    reports={};controller=notebook_python.absolute()
    with tempfile.TemporaryDirectory(prefix='isophotonix-film-replays-') as temp:
        root=Path(temp)
        for name in ('python','notebook'):
            run=root/name;run.mkdir()
            with zipfile.ZipFile(io.BytesIO(archive)) as contents:
                if contents.read('project.json')!=(folder/'project.json').read_bytes():raise ValueError('Export changed immutable scene.')
                contents.extractall(run)
            env={**os.environ,'PATH':str(controller.parent)+os.pathsep+os.environ['PATH'],
                 'JUPYTER_RUNTIME_DIR':str(run/'jupyter'),'MPLCONFIGDIR':str(run/'mpl'),'IPYTHONDIR':str(run/'ipy')}
            env.pop('PYTHONPATH',None)
            if name=='python':
                cmd=[str(controller),'study.py','--output','computed']
            else:
                code="from verify_design_exports import execute_notebook;from pathlib import Path;execute_notebook(Path.cwd(),'study.ipynb',120)"
                cmd=[str(controller),'-c',"import sys;sys.path.insert(0,"+repr(str(ROOT/'scripts'))+");"+code]
            with (run/'readout.log').open('w') as log:
                proc=subprocess.run(cmd,cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            if proc.returncode:raise RuntimeError((run/'readout.log').read_text()[-1900:])
            output=run/'computed' if name=='python' else next((run/'output').iterdir())
            check=json.loads((output/'reproduction-check.json').read_bytes())
            m=json.loads((output/'metadata.json').read_bytes())
            with np.load(folder/'arrays.npz') as a,np.load(output/'arrays.npz') as b:
                keys=('r','t','R','T','A','field') if case=='film' else ('fields','epsilon','design_epsilon','probe_electric','probe_times_fs')
                if case in ('etched-profile','fdtdx-lorentz'):
                    if set(a.files)!=set(b.files):raise ValueError('Finite layout replay array names changed.')
                    keys=sorted(a.files)
                if case=='uniaxial':
                    if set(a.files)!=set(b.files):
                        raise ValueError('Native tensor replay array names changed.')
                    required={'design_object_labels','tensor_sample_labels','tensor_sample_positions_um','tensor_native_inverse_xyz',
                              'fields','epsilon','design_epsilon','probe_electric','probe_times_fs'}
                    if not required<=set(a.files):
                        raise ValueError('Required native tensor samples are missing.')
                    keys=sorted(a.files)
                if case=='laser':keys=('probe_ex','rate_carriers_m2','rate_photons_m2','rate_left_steady_w_m2','rate_right_trace_w_m2')
                if case=='dbr':keys=('field','probe_ex','energy','escape_front','escape_rear','absorbed_core')
                if case=='heat':keys=('heat_dft_final','heat_generation_w_m3','heat_face_temperature_k','heat_mid_temperature_k','heat_flux_plus_z_w_m2')
                error=max(float(np.max(abs(a[k].astype(complex)-b[k].astype(complex)),initial=0)) for k in keys)
            reports[name]={'physical_results_passed':check['physical_results_passed'],'all_arrays_exact':check['all_arrays_exact'],
                    'versions_match':check['versions_match'],'runtime_source_preserved':check['recorded_implementation_preserved'],
                    'actual_device':m['actual_device'],'native_worker_seconds':m['total_seconds'] if case not in ('layout','uniaxial','etched-profile','fdtdx-lorentz') else m['timings']['total_s'],'largest_complex_power_or_field_difference':error,
                    'arrays_sha256':hashlib.sha256((output/'arrays.npz').read_bytes()).hexdigest()}
            if case=='fdtdx-lorentz':
                original=json.loads((folder/'metadata.json').read_bytes())
                if original['source']['current_check']!=m['source']['current_check'] or original['actual_device']!=m['actual_device']:
                    raise ValueError('Standalone finite layout differs in physical current or native execution target.')
                reports[name].update(current_check=m['source']['current_check'],physics_target_preserved=check['actual_target_preserved'],
                    native_performance=m['performance'],all_native_array_names=keys)
            if name=='notebook':
                cells=[v for v in json.loads((run/'executed-study.ipynb').read_bytes())['cells'] if v['cell_type']=='code']
                reports[name].update(executed_code_cells=len(cells),physical_plot_rendered=any('image/png' in o.get('data',{})
                        for cell in cells for o in cell['outputs']))
    report={'schema':f'isophotonix-causal-{case}-export-qualification-v1','input_job':job,
            'bundle_sha256':hashlib.sha256(archive).hexdigest(),'replays':reports,
            'passed':all(r['physical_results_passed'] and r['runtime_source_preserved'] and
                         r['largest_complex_power_or_field_difference']<=1e-9 for r in reports.values())
                         and reports['notebook']['physical_plot_rendered']}
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    if not report['passed']:raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['acquire','analyze','replay'])
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=PROTOCOL)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--notebook-python',type=Path,default=ROOT/'.local/notebook-qa/bin/python')
    args=parser.parse_args()
    if args.action=='acquire':acquire(args.state.resolve(),args.protocol)
    elif args.action=='analyze':analyze(args.state.resolve(),args.receipt)
    else:replay(args.state.resolve(),args.receipt,args.notebook_python)


if __name__=='__main__':main()

"""Verify the unmodified public project Python and executed notebook against their original native strip fields."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
from qualify_fabricated_circuit import ROOT,sha,load,save
from analyze_strip_vector_modes import field_audit


def verify(bundle,job_folder,python,receipt):
    with ZipFile(bundle) as z:
        for key in ('config.json','project.json','reference/config.json','reference/metadata.json'):
            if json.loads(z.read(key)) != load(job_folder/Path(key).name):
                raise ValueError('A saved physical project, configuration or native metadata value changed.')
        for name in ('arrays.npz','implementation.zip'):
            if z.read('reference/'+name)!=(job_folder/name).read_bytes():
                raise ValueError('Reference native fields or numerical implementation differ from the completed run.')
    python=python.absolute();original=load(job_folder/'metadata.json')
    results={}
    with tempfile.TemporaryDirectory(prefix='isophotonix-vector-strip-replay-') as tmp:
        for label in ('python','notebook'):
            run=Path(tmp)/label;run.mkdir()
            with ZipFile(bundle) as z:z.extractall(run)
            env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PATH':str(python.parent)+os.pathsep+os.environ['PATH'],
                 'IPYTHONDIR':str(run/'ipython'),'JUPYTER_RUNTIME_DIR':str(run/'jupyter'),'MPLCONFIGDIR':str(run/'mpl')}
            env.pop('PYTHONPATH',None);env.pop('MPLBACKEND',None)
            if label=='python':
                args=[str(python),'study.py','--output','computed']
            else:
                code="from pathlib import Path;import sys;sys.path.insert(0,"+repr(str(ROOT/'scripts'))+");from verify_design_exports import execute_notebook;execute_notebook(Path.cwd(),'study.ipynb',180)"
                args=[str(python),'-c',code]
            proc=subprocess.run(args,cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
            if proc.returncode:raise ValueError(proc.stdout[-1300:])
            generated=run/'computed' if label=='python' else next((run/'output').iterdir())
            result=load(generated/'metadata.json');check=load(generated/'reproduction-check.json')
            with np.load(job_folder/'arrays.npz') as ref,np.load(generated/'arrays.npz') as current:
                if set(ref.files)!=set(current.files):raise ValueError('Replayed array set changed.')
                errors={k:float(abs(current[k]-ref[k]).max()) for k in ref.files}
                audit,valid=field_audit(current,result)
            exact=all(v==0 for v in errors.values())
            fields=('n_eff','beta_rad_per_um','mode_area_um2','native_group_velocity_over_c','energy_velocity_over_c')
            differences={k:float(result['metrics'][k]-original['metrics'][k]) for k in fields}
            gates={'native_artifacts':valid,'requested_target':check['actual_target_preserved'] and result['actual_device']=='CPU',
                   'same_native_versions':check['versions_match'],'implementation':check['recorded_implementation_preserved'],
                   'same_project':result['config']==original['config'],'physical_reproduction':check['physical_results_passed'],
                   'native_fields':max(errors.values())<=1e-7,'native_metrics':max(abs(v) for v in differences.values())<=1e-8}
            report={'metrics_signed_differences':differences,'array_max_absolute_error':errors,'exact_native_arrays':exact,
                    'actual_device':result['actual_device'],'native_versions':result['versions'],'gates':gates,
                    'timings':result['timings'],'arrays_sha256':sha(generated/'arrays.npz'),'independent':audit}
            if label=='notebook':
                nb=load(run/'executed-study.ipynb');cells=[c for c in nb['cells'] if c['cell_type']=='code']
                outputs=[o for cell in cells for o in cell['outputs']];plots=sum('image/png' in o.get('data',{}) for o in outputs)
                report.update(executed_code_cells=len(cells),rendered_native_figures=plots)
                gates['figures_rendered']=plots>=1 and all(cell['execution_count'] is not None for cell in cells)
            if not exact:
                evidence=bundle.parent/('measured-standalone-'+label)
                evidence.mkdir(exist_ok=False)
                for name in ('arrays.npz','metadata.json','reproduction-check.json'):shutil.copyfile(generated/name,evidence/name)
            results[label]=report
    report={'schema':'isophotonix-strip-vector-export-verification','version':1,'input_job':job_folder.name,
            'bundle_sha256':sha(bundle),'original_arrays_sha256':sha(job_folder/'arrays.npz'),'replays':results,
            'passed':all(all(r['gates'].values()) for r in results.values())}
    save(receipt,report)
    print({label:{'bitwise':r['exact_native_arrays'],'max_difference':max(r['array_max_absolute_error'].values()),'checks':r['gates']} for label,r in results.items()})
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--job-folder',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--notebook-python',type=Path,default=ROOT/'.local/notebook-qa/bin/python')
    args=parser.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});verify(args.bundle,args.job_folder,args.notebook_python,args.output)

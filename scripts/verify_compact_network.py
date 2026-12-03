"""Check measured two-gap composition against independent closed-form and transfer-matrix equations."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from isophotonix.circuit import model_from_job,network_bundle,solve_circuit

# Registered before acquisition: all five original qualified bins, unchanged coordinates
# and source checksums; independent transfer and scalar multiple-reflection expressions
# within 1e-12 absolute complex amplitude, exported engines within the same bound.
TOL=1e-12


def chain(s):
    a,b,c,d=s.flatten()
    return np.array([[1/c,-d/c],[a/c,b-a*d/c]])


def reduce_two(a,b,p):
    loop=1-a[1,1]*b[0,0]*p*p
    return np.array([[a[0,0]+a[0,1]*b[0,0]*a[1,0]*p*p/loop,
                      a[0,1]*b[0,1]*p/loop],
                     [b[1,0]*a[1,0]*p/loop,
                      b[1,1]+b[1,0]*a[1,1]*b[0,1]*p*p/loop]])


def notebook(folder):
    import nbformat
    from nbclient import NotebookClient
    doc=nbformat.read('network.ipynb',as_version=4);nbformat.validate(doc)
    NotebookClient(doc,kernel_name='python3',timeout=90).execute()
    cell=next(c for c in doc.cells if c.cell_type=='code')
    if cell.execution_count is None:raise ValueError('Notebook did not execute.')
    outputs=[o.text for o in cell.outputs if o.output_type=='stream' and o.name=='stdout']
    Path(folder).write_text(json.dumps(json.loads(''.join(outputs))))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path)
    parser.add_argument('--notebook-python',type=Path,default=ROOT/'.local/notebook-qa/bin/python')
    parser.add_argument('--receipt',type=Path);parser.add_argument('--execute-notebook',type=Path)
    args=parser.parse_args()
    if args.execute_notebook:return notebook(args.execute_notebook)
    data=json.loads((ROOT/'examples/measured-gap-network.json').read_bytes());model=model_from_job(args.job)
    if data['models']['gap']!=model:raise ValueError('Distributed component bytes do not match the original measured job.')
    with np.load(args.job/'sparameters.npz',allow_pickle=False) as saved:
        native=saved['s'];native_w=saved['wavelength_um'];native_mask=saved['valid_bin']
    api=solve_circuit(data);result=np.asarray(api['s_real'])+1j*np.asarray(api['s_imag'])
    independent=[];closed=[]
    for s in native:
        a,b,c,d=(chain(s)@chain(s)).flatten()
        independent.append([[c/a,d-c*b/a],[1/a,-b/a]])
        closed.append(reduce_two(s,s,1.))
    errors={'transfer_matrix_max_abs':float(np.max(abs(result-np.array(independent)))),
            'multiple_reflections_max_abs':float(np.max(abs(result-np.array(closed))))}
    bundle=network_bundle(data)
    with tempfile.TemporaryDirectory(prefix='isophotonix-circuit-replay-') as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(io.BytesIO(bundle)) as z:z.extractall(folder)
        python=args.notebook_python.absolute()
        env={**os.environ,'PATH':str(python.parent)+os.pathsep+os.environ['PATH'],'JUPYTER_RUNTIME_DIR':str(folder/'jupyter'),
             'IPYTHONDIR':str(folder/'ipython'),'MPLCONFIGDIR':str(folder/'mpl')}
        env.pop('PYTHONPATH',None)
        p=json.loads(subprocess.check_output([str(python),'run.py'],cwd=folder,env=env,timeout=90))
        subprocess.run([str(python),str(Path(__file__).resolve()),'--execute-notebook','executed.json'],
                       cwd=folder,env=env,check=True,timeout=120)
        b=json.loads((folder/'executed.json').read_bytes())
        for key,other in (('python',p),('jupyter',b)):
            if other['valid_bin']!=api['valid_bin']:raise ValueError('Replay mask changed.')
            s=np.asarray(other['s_real'])+1j*np.asarray(other['s_imag'])
            errors[key+'_max_abs']=float(np.max(abs(s-result)))
    s21=result[:,1,0]
    report={'schema':'isophotonix-compact-network-qualification-v1','source':model['source'],
            'native_samples_verified':bool(np.array_equal(native_w,api['wavelength_um']) and np.array_equal(native_mask,api['valid_bin'])),
            'max_abs_amplitude_tolerance':TOL,'errors':errors,'all_bins_qualified':all(api['valid_bin']),
            'export_solver_sha256':hashlib.sha256((ROOT/'backend/compact_network.py').read_bytes()).hexdigest(),
            'case':'Two independently positioned identical measured 0.375 µm finite-height gap components; zero extra line between local monitor planes.',
            'wavelength_um':api['wavelength_um'],'transmission_power':(abs(s21)**2).tolist(),
            'transmission_phase_rad':np.angle(s21).tolist(),'external_max_singular_value':max(x['maximum_singular_value'] for x in api['rows']),
            'reciprocity_passed_bins':sum(x['reciprocal'] for x in api['rows']),
            'passivity_passed_bins':sum(x['passive'] for x in api['rows']),
            'maximum_reciprocity_abs':max(x['reciprocity_max_abs'] for x in api['rows']),
            'conditioning':[x['condition_number'] for x in api['rows']],
            'scope':'Verified single-mode network reduction and software replay. The assembled circuit was not separately simulated electromagnetically.'}
    report['passed']=bool(report['native_samples_verified'] and report['all_bins_qualified'] and all(x<=TOL for x in errors.values()))
    with args.receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(errors))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()

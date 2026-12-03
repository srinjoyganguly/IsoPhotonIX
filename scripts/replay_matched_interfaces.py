"""Execute the normal saved-run Python and notebook exports and compare every native array."""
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
from backend.reproduce import study_bundle


def replay(folder,controller,scratch,*,require_bitwise=True):
    read=lambda name:json.loads((folder/name).read_bytes())
    export=study_bundle(read('config.json'),folder,project_snapshot=((folder/'project.json').read_bytes(),read('project-origin.json')))
    results={}
    for kind in ('python','notebook'):
        with tempfile.TemporaryDirectory(dir=scratch,prefix='matched-export-') as temp:
            run=Path(temp)
            with zipfile.ZipFile(io.BytesIO(export)) as archive:
                if archive.read('project.json')!=(folder/'project.json').read_bytes():
                    raise ValueError('Exported immutable project changed.')
                archive.extractall(run)
            env={**os.environ,'PATH':str(controller.parent)+os.pathsep+os.environ['PATH'],
                 'JUPYTER_RUNTIME_DIR':str(run/'jupyter'),'MPLCONFIGDIR':str(run/'mpl'),'IPYTHONDIR':str(run/'ipy')}
            env.pop('PYTHONPATH',None)
            if kind=='python':
                command=[str(controller),'study.py','--output','computed']
            else:
                helper=Path(__file__).resolve().parent
                code=("import sys;sys.path.insert(0,sys.argv[1]);from pathlib import Path;"
                      "from verify_design_exports import execute_notebook;execute_notebook(Path.cwd(),'study.ipynb',360)")
                command=[str(controller),'-c',code,str(helper)]
            proc=subprocess.run(command,cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=540)
            if proc.returncode:raise ValueError(proc.stdout.decode(errors='replace')[-2400:])
            output=run/'computed' if kind=='python' else next((run/'output').iterdir())
            checked=json.loads((output/'reproduction-check.json').read_bytes())
            if not checked['passed']:raise ValueError('Exported study failed native reference checks.')
            with np.load(folder/'arrays.npz',allow_pickle=False) as a,np.load(output/'arrays.npz',allow_pickle=False) as b:
                if set(a.files)!=set(b.files):raise ValueError('Native replay array keys changed.')
                exact=all(np.array_equal(a[k],b[k]) for k in a.files)
                differences={}
                for key in a.files:
                    if not np.array_equal(a[key],b[key]):
                        delta=np.abs(a[key]-b[key])
                        differences[key]={'max_abs':float(np.max(delta,initial=0)),
                                          'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(a[key]),1e-30))}
                if not exact and require_bitwise:raise ValueError(f'Native replay array differences: {differences}')
                results[kind]=dict(native_arrays=len(a.files),bitwise_equal=exact,reference_passed=checked['passed'],
                                   differences=differences)
    return dict(bundle_sha256=hashlib.sha256(export).hexdigest(),results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path);p.add_argument('--controller',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out={}
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    for s in ('meep','fdtdx'):
        out[s]=replay(args.raw/f'{s}-r20-full',args.controller.absolute(),args.raw.parent)
        print(s,out[s],flush=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')

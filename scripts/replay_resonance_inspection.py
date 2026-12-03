"""Verify GUI-exported reference, Python and notebook in separate disposable directories."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from backend.resonance_io import inspection_bundle


def _digest(data):
    return sha256(data).hexdigest()


def _run(command, folder, env):
    p=subprocess.run(command,cwd=folder,env=env,capture_output=True,text=True,timeout=100)
    if p.returncode:
        raise ValueError('Standalone execution failed: '+(p.stdout+p.stderr)[-1200:])
    return p.stdout


def replay(path, controller):
    members={'spectrum.json','manifest.json','reference.json','resonance.py','run.py','inspection.ipynb','LICENSE','README.md'}
    with ZipFile(path) as z:
        if len(z.namelist())!=len(members) or set(z.namelist())!=members or sum(f.file_size for f in z.infolist())>16*1024*1024:
            raise ValueError('Expected an unmodified local power-inspection export.')
        input_data=json.loads(z.read('spectrum.json'));kind=json.loads(z.read('manifest.json'))['kind']
        with ZipFile(BytesIO(inspection_bundle(input_data,kind))) as expected:
            if any(z.read(k)!=expected.read(k) for k in members):
                raise ValueError('Export differs from the registered local source or original numerical result.')
        report=json.loads(z.read('reference.json'))
        env=dict(os.environ,PATH=str(controller.parent)+os.pathsep+os.environ['PATH'],
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env.pop('PYTHONPATH',None)
        routes={}
        with TemporaryDirectory(prefix='isophotonix-resonance-replay-') as temp:
            for route in ('python','notebook'):
                folder=Path(temp)/route;folder.mkdir();z.extractall(folder)
                if route=='python':
                    output=_run([controller,'run.py'],folder,env)
                else:
                    code="""import nbformat
from nbclient import NotebookClient
from pathlib import Path
notebook=nbformat.read('inspection.ipynb',as_version=4)
NotebookClient(notebook,kernel_name='python3',timeout=60,resources={'metadata':{'path':str(Path.cwd())}}).execute()
cell=notebook.cells[-1]
if cell.execution_count!=1 or any(v.output_type!='stream' for v in cell.outputs):
    raise ValueError('The notebook inspection cell did not execute cleanly.')
print(''.join(o.text for o in cell.outputs),end='')
"""
                    output=_run([controller,'-c',code],folder,env)
                result=json.loads(output)
                if result!=report:raise ValueError('Native qualification, intervals or measured powers differed on '+route)
                routes[route]={'identical_full_result':True,'features':len(result['features']),
                               'sample_count':result['sample_count'],
                               'output_sha256':_digest(json.dumps(result,sort_keys=True,separators=(',',':')).encode())}
        return {'zip_sha256':_digest(path.read_bytes()),'pure_python_sha256':_digest(z.read('resonance.py')),
                'input_sha256':_digest(z.read('spectrum.json')),'source':input_data['source'],'routes':routes}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('archives',type=Path,nargs='+')
    args=p.parse_args()
    result={p.name:replay(p,args.controller.absolute()) for p in args.archives}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

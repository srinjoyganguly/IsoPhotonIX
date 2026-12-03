"""Run the original fit export as a standalone Python program and in an independent Jupyter kernel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile


def check(bundle,python):
    network_free={'PYTHONNOUSERSITE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    env={**os.environ,**network_free,'PATH':str(python.parent)+os.pathsep+os.environ['PATH']}
    env.pop('PYTHONPATH',None)
    with tempfile.TemporaryDirectory(prefix='isophotonix-fit-export-') as td,zipfile.ZipFile(bundle) as z:
        root=Path(td)
        if any(Path(name).is_absolute() or '..' in Path(name).parts for name in z.namelist()):raise ValueError('Invalid source bundle path.')
        z.extractall(root)
        saved=json.loads((root/'reference.json').read_bytes())
        raw=subprocess.run([str(python),'replay.py','--output','recomputed.json'],cwd=root,check=True,
                           env=env,capture_output=True,text=True,timeout=75)
        report=json.loads(raw.stdout);assert report['matches_saved_fit']
        assert json.loads((root/'recomputed.json').read_bytes())==saved
        code="""import json,sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
book=nbformat.read('replay.ipynb',as_version=4)
book.cells.append(nbformat.v4.new_code_cell("assert matches and result == __import__('json').loads(__import__('pathlib').Path('reference.json').read_bytes())"))
NotebookClient(book,timeout=75,kernel_name='python3',resources={'metadata':{'path':str(Path.cwd())}}).execute()
print(json.dumps({'executed_cells':sum(c.cell_type=='code' and c.execution_count is not None for c in book.cells)}))"""
        native=subprocess.run([str(python),'-c',code],cwd=root,env=env,capture_output=True,text=True,timeout=120)
        if native.returncode:raise RuntimeError(native.stderr[-2000:])
        return dict(schema='isophotonix-measured-fit-offline-replays-v1',bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
                    source_table_sha256=saved['table_sha256'],method=saved['method'],weighting=saved['weighting'],
                    samples=len(saved['samples']),all_python_result_values_equal=True,all_jupyter_result_values_equal=True,
                    **json.loads(native.stdout))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('bundle','python','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();result=check(a.bundle,a.python.absolute());a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result)

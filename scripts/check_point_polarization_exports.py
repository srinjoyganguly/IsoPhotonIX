"""Replay the offline CLI export for qualified and unsettled native point probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from qualify_fabricated_circuit import ROOT,load,save,sha


def execute_book(work):
    import nbformat
    import numpy as np
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager
    spec=work/'kernels/python3';spec.mkdir(parents=True)
    save(spec/'kernel.json',{'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                             'display_name':'Local polarization replay','language':'python'})
    book=nbformat.read(work/'replay.ipynb',as_version=4)
    client=NotebookClient(book,timeout=90,kernel_name='python3')
    client.km=client.create_kernel_manager()
    client.km.kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(spec.parent)])
    client.execute();nbformat.write(book,work/'executed-polarization.ipynb')
    print(np.__version__)


def check(state,original,output,site=None):
    source=ROOT/'src' if site is None else site.resolve()
    cli=(ROOT/'.venv/bin/isophotonix' if site is None else source/'bin/isophotonix')
    controller=ROOT/'.local/notebook-qa/bin/python'
    records={}
    env={**os.environ,'PYTHONPATH':str(source)}
    for name,folder in [('qualified',state/'runs'/load(state/'control.json')['job']),
                        ('inconclusive',original/'runs'/load(original/'guide-r24.json')['job'])]:
        from backend.causal_layout import probe_response
        trace=probe_response(folder);stop=trace['times_fs'][-1];start=stop-5*trace['wavelength_um']/.299792458
        with tempfile.TemporaryDirectory(prefix='isophotonix-polarization-export-') as tmp:
            work=Path(tmp)
            options=[str(folder),'--plane','xy','--start-fs',str(start),'--stop-fs',str(stop)]
            for cmd,target in [('polarization','direct.json'),('polarization-export','analysis.zip')]:
                subprocess.run([cli,'material',cmd,*options,'-o',target],env=env,cwd=work,check=True)
            with zipfile.ZipFile(work/'analysis.zip') as ar:
                manifest=json.loads(ar.read('manifest.json'))
                for key,digest in manifest['sha256'].items():
                    assert hashlib.sha256(ar.read(key)).hexdigest()==digest
                ar.extractall(work)
            settings={**os.environ,'JUPYTER_RUNTIME_DIR':str(work/'jupyter'),'IPYTHONDIR':str(work/'ipython'),
                      'MPLCONFIGDIR':str(work/'mpl')};settings.pop('PYTHONPATH',None)
            py=json.loads(subprocess.check_output([controller,'replay.py'],cwd=work,env=settings))
            numpy_version=subprocess.check_output([controller,Path(__file__).resolve(),'_notebook','--state',str(work)],
                                                   cwd=work,env=settings,text=True).strip()
            cells=[c for c in load(work/'executed-polarization.ipynb')['cells'] if c['cell_type']=='code']
            console=''.join(''.join(v.get('text',[])) for cell in cells for v in cell['outputs'])
            ref=load(work/'reference.json')
            assert ref==py['result']==load(work/'direct.json') and ref['status']==name and py['matches_saved_result']
            assert len(cells)==2 and all(c['execution_count'] for c in cells) and 'Matches stored result: True' in console
            capture=state/('published-ellipse-'+name+('-installed' if site else '-source'))
            capture.mkdir(exist_ok=True)
            for file in ('analysis.zip','executed-polarization.ipynb'):
                with (capture/file).open('xb') as f:f.write((work/file).read_bytes())
            records[name]={'original_arrays_sha256':sha(folder/'arrays.npz'),'analysis_sha256':sha(work/'analysis.zip'),
                'trace_sha256':sha(work/'probe.json'),'result_sha256':sha(work/'reference.json'),
                'status':ref['status'],'gates':ref['failed_gates'],'cli_and_python_match':True,
                'notebook_exact':True,'executed_code_cells':len(cells),'numpy':numpy_version,
                'executed_notebook_sha256':sha(work/'executed-polarization.ipynb')}
    save(output,{'schema':'isophotonix-point-polarization-replay-v1','installed':site is not None,'cases':records})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['check','_notebook'])
    p.add_argument('--state',required=True,type=Path);p.add_argument('--original',type=Path);p.add_argument('--receipt',type=Path)
    p.add_argument('--site',type=Path);args=p.parse_args()
    if args.action=='_notebook':execute_book(args.state.resolve())
    else:check(args.state.resolve(),args.original.resolve(),args.receipt.resolve(),args.site)

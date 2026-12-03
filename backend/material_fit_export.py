"""Package a self-contained measured material fit with editable samples, diagnostics and numerical source."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pydantic
from .material_fit import FitRequest, fit_optical_table


def fit_bundle(request):
    spec = FitRequest.model_validate(request)
    reference = fit_optical_table(spec)
    def encode(value):
        return (json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode()
    rows = io.StringIO(newline='')
    writer = csv.DictWriter(rows,fieldnames=list(reference['samples'][0]))
    writer.writeheader()
    writer.writerows(reference['samples'])
    root = Path(__file__).resolve().parent
    files = {'inputs.json':encode(spec.model_dump(exclude_none=True)), 'reference.json':encode(reference),
             'samples.csv':rows.getvalue().encode(), 'backend/__init__.py':b'',
             'requirements.txt':f'numpy=={np.__version__}\npydantic=={pydantic.__version__}\n'.encode(),
             'LICENSE':(root.parent/'LICENSE').read_bytes()}
    for module in ('material_fit','material_fit_refinement','geometry_draft'):
        files['backend/'+module+'.py']=(root/(module+'.py')).read_bytes()
    code = """from pathlib import Path
import hashlib
import json
import numpy as np
from backend.material_fit import fit_optical_table

ROOT = Path(__file__).resolve().parent

def replay(inputs=None):
    manifest = json.loads((ROOT/'manifest.json').read_bytes())
    for name, expected in manifest['sha256'].items():
        if name == 'inputs.json' and inputs is not None:
            continue
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Changed original file: '+name)
    value = json.loads((ROOT/'inputs.json').read_bytes()) if inputs is None else inputs
    report = fit_optical_table(value)
    saved = json.loads((ROOT/'reference.json').read_bytes())
    match = (report['table_sha256']==saved['table_sha256'] and report['method']==saved['method']
             and report['weighting']==saved['weighting'] and report['limits']==saved['limits']
             and report['max_poles']==saved['max_poles'] and report['checks']==saved['checks']
             and all(np.allclose([s[k] for s in report['samples']], [s[k] for s in saved['samples']],
                                 rtol=1e-7,atol=1e-10) for k in ('fit_n','fit_k')))
    return report, bool(match)

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Replay the original fit or read an edited input file.')
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result,match=replay(json.loads(args.inputs.read_bytes()) if args.inputs else None)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({'matches_saved_fit':match,'qualified':result['qualified'],'held_out_errors':result['held_out_errors']}))
    if args.inputs is None and not match: raise SystemExit(1)
"""
    files['replay.py'] = code.encode()
    cells = [
        {'id':'scope','cell_type':'markdown','metadata':{},'source':'# Measured material fit\nRecompute the passive fit from the original training wavelengths. Compare the measured and fitted n and k at every held-out wavelength.'},
        {'id':'fit','cell_type':'code','metadata':{},'source':"from replay import replay\nresult, matches = replay()\nassert matches\nprint(result['method'], result['qualified'], result['held_out_errors'])",'execution_count':None,'outputs':[]},
        {'id':'held','cell_type':'code','metadata':{},'source':"for s in result['samples']:\n    if s['held_out']:\n        print(s['wavelength_um'], s['n'], s['fit_n'], s['k'], s['fit_k'])",'execution_count':None,'outputs':[]}]
    files['replay.ipynb']=encode({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':cells})
    files['README.md']=('Install the two pinned numerical dependencies from requirements.txt. Run python replay.py or execute replay.ipynb locally. '
         'To explore another input, copy inputs.json, edit the copy, and run python replay.py --inputs copy.json --output result.json. '
         'Data provenance and any declared license appear in inputs.json. The film simulation has its own native simulation export.\n').encode()
    files['manifest.json']=encode({'schema':'isophotonix-material-fit-export-v1','sha256':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}})
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
    return stream.getvalue()

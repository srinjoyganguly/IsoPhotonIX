"""A portable, offline replay of the fitted polarization at one stored field probe."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from .polarization import analyze_trace


def _json(value):
    return (json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode()


def bundle(trace,*,plane,start_fs,stop_fs):
    selected={k:trace[k] for k in ('field_components','times_fs','electric','wavelength_um','position_um','source_um')}
    options={'plane':plane,'start_fs':start_fs,'stop_fs':stop_fs}
    reference=analyze_trace(selected,**options)
    code="""from pathlib import Path
import json
from polarization import analyze_trace


def replay(root):
    read=lambda filename: json.loads((root/filename).read_bytes())
    model=read('window.json')
    raw=(root/'probe.json').read_bytes()
    result=analyze_trace(json.loads(raw),**model)
    return result, result==read('reference.json')


if __name__=='__main__':
    result,equal=replay(Path(__file__).resolve().parent)
    print(json.dumps({'matches_saved_result':equal,'result':result},indent=2,ensure_ascii=False))
"""
    first="from pathlib import Path\nfrom replay import replay\nresult, equal = replay(Path.cwd())\nprint('Matches stored result:', equal)\nprint(result['status'], result['failed_gates'])"
    second="result['ellipse'] if result['ellipse'] is not None else result['diagnostics']"
    book={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},
          'cells':[{'id':'scope','cell_type':'markdown','metadata':{},'source':['# Point-probe polarization\n','This fit reuses the measured vector trace and explicit time window. Field amplitudes are in source units.']},
                   *[{'id':cell_id,'cell_type':'code','metadata':{},'source':source,'outputs':[],'execution_count':None}
                     for cell_id,source in [('fit',first),('inspect',second)]]]}
    files={'probe.json':_json(selected),'window.json':_json(options),'reference.json':_json(reference),
           'polarization.py':Path(__file__).with_name('polarization.py').read_bytes(),'replay.py':code.encode(),
           'replay.ipynb':_json(book),'requirements.txt':('numpy=='+np.__version__+'\n').encode(),
           'README.md':('Install requirements.txt, then run python replay.py or execute replay.ipynb beside the JSON files. '
              'The fitted ellipse describes the coherent field in one plane at one recorded location. The separate completed-study source bundle reruns the electromagnetic simulation.\n').encode()}
    from .reproduce import ROOT
    files['LICENSE']=(ROOT/'LICENSE').read_bytes()
    files['manifest.json']=_json({'schema':'isophotonix-point-polarization-export-v1','sha256':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}})
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for key,value in files.items():archive.writestr(key,value)
    return stream.getvalue()

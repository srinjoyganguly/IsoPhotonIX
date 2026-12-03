"""Portable Python and Jupyter comparison using the same tested numerical implementation."""
import io
import json
from pathlib import Path
import zipfile

from ._resources import activate_backend
root=activate_backend()
from backend import compact_network, direct_circuit
from backend.reproduce import _cell,_notebook


def comparison_bundle(network,direct_model,**limits):
    """Freeze complete complex input records, tolerances, numerical code and expected comparison."""
    reference=direct_circuit.compare_direct(network,direct_model,**limits)
    script="""from pathlib import Path
import json
from backend.direct_circuit import compare_direct

def replay(root):
    read = lambda name: json.loads((root/name).read_bytes())
    result = compare_direct(read('network.json'), read('direct.json'), **read('limits.json'))
    return result, result == read('reference.json')

if __name__ == '__main__':
    result, identical = replay(Path(__file__).resolve().parent)
    print(json.dumps({'matches_saved_result':identical, 'comparison_status':result['status'],
                      'channel_samples':result['qualification_counts']},indent=2))
"""
    book=_notebook([_cell('markdown','# Direct full-device comparison\n\nInputs retain their native modal samples and reference planes. Run this notebook beside the supplied JSON files.','scope'),
        _cell('code',"from pathlib import Path\nfrom compare import replay\nresult, identical = replay(Path.cwd())\nprint('Matches the saved result:', identical)\nprint(result['status'], result['qualification_counts'])",'compare'),
        _cell('code',"[(r['wavelength_um'],r['channel'],r['status'],r.get('signed_power_delta'),r.get('signed_phase_delta_rad')) for r in result['rows']]",'channels')])
    def encode(obj):return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    import numpy
    members={'backend/__init__.py':b'', 'backend/direct_circuit.py':Path(direct_circuit.__file__).read_bytes(),
             'backend/compact_network.py':Path(compact_network.__file__).read_bytes(),'network.json':encode(network),
             'direct.json':encode(direct_model),'limits.json':encode(reference['limits']),'reference.json':encode(reference),
             'compare.py':script.encode(),'compare.ipynb':book,'LICENSE':(root/'LICENSE').read_bytes(),
             'requirements.txt':f'numpy=={numpy.__version__}\n'.encode(),
             'README.md':b'Install the pinned NumPy in a local Python 3.11 environment. Run python compare.py or open compare.ipynb. Edit the JSON inputs and limits to run a new comparison. The saved S data are frequency-domain measurements from simulations. This local replay evaluates their network and compares it with the recorded direct full-wave result. To launch a new electromagnetic acquisition, run the physical project in IsoPhotonIX.\n'}
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in members.items():
            info=zipfile.ZipInfo(name)
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,data)
    return archive.getvalue()

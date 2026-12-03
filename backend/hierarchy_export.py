"""Export the physical child placements and their measured network as an editable local study."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from . import calibrated_network, compact_network
from .reproduce import _cell, _notebook


def bundle(network, placements, *, mask=None, schematic=None):
    reference = calibrated_network.reduce_hierarchy(network,placements)
    if mask is not None and (len(mask)>4*1024*1024 or not mask.startswith((b'%SEMI-OASIS',bytes.fromhex('00060002')))):
        raise ValueError('Choose a native GDSII or OASIS mask up to 4 MiB.')
    if schematic is not None and (not isinstance(schematic,dict) or schematic.get('schema') not in ('isophotonix-abutment-lvs-v1','isophotonix-abutment-lvs-v2')):
        raise ValueError('Choose a supported physical pin schematic.')
    def encode(value):
        return (json.dumps(value, allow_nan=False, indent=2) + '\n').encode()

    calculation = """from pathlib import Path
import json
import numpy as np
from optics.calibrated_network import reduce_hierarchy

def read(name):
    return json.loads(Path(name).read_bytes())

network = read('network.json')
placements = read('placements.json')
model = reduce_hierarchy(network, placements)
original = read('reference.json')
keys = ('project_sha256', 'config_sha256')
if all(model['source'][key] == original['source'][key] for key in keys):
    for key in ('ports', 'valid_bin', 'wavelength_um', 'basis_id', 'phase_convention'):
        if model[key] != original[key]:
            raise ValueError('Original port sampling or phase convention changed: ' + key)
    for key in ('s_real', 's_imag'):
        for valid, current, prior in zip(model['valid_bin'], model[key], original[key], strict=True):
            if valid:
                np.testing.assert_allclose(current, prior, rtol=1e-10, atol=1e-12)
Path('calculated-model.json').write_text(json.dumps(model, indent=2, allow_nan=False) + '\\n')
print(model['name'], len(model['ports']), 'ports;', sum(model['valid_bin']), 'qualified wavelengths')
"""
    help_text = ('Edit network.json and placements.json to change the circuit and its physical child origins. '
                 'Run python run.py or run every cell in network.ipynb from this directory. '
                 'The calculation checks internal port separations, composes the recorded complex optical channels '
                 'and writes calculated-model.json in the parent reference planes. '
                 'The exported mask and connectivity schematic, when present, describe the saved design. '
                 'Moving optical reference planes in this calculation does not redraw a mask.')
    files = {'network.json': encode(network), 'placements.json': encode(placements), 'reference.json': encode(reference),
             'run.py': calculation.encode(), 'network.ipynb': _notebook([
                 _cell('markdown', '# Measured hierarchical circuit\n\n' + help_text, 'scope'),
                 _cell('code', calculation, 'calculate-model')]),
             'requirements.txt': f'numpy=={np.__version__}\n'.encode(),
             'README.md': (help_text + '\n').encode(), 'optics/__init__.py': b'',
             'optics/compact_network.py': Path(compact_network.__file__).read_bytes(),
             'optics/calibrated_network.py': Path(calibrated_network.__file__).read_bytes(),
             'LICENSE': (Path(__file__).resolve().parents[1] / 'LICENSE').read_bytes()}
    if mask is not None:
        files['design.oas' if mask.startswith(b'%SEMI-OASIS') else 'design.gds'] = mask
    if schematic is not None:
        files['schematic.json'] = encode(schematic)
    stream = BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return stream.getvalue()


def fullwave_example():
    """Package the actual independently simulated four-port mask and native CPU solver source."""
    import hashlib
    import inspect
    from scripts import calibrate_multiport as native

    root=Path(__file__).resolve().parents[1]
    fixture=root/'examples/hierarchical-coupler'
    original=json.loads((fixture/'direct-em.json').read_bytes())
    reference=original['reference']
    identity='\n'.join(inspect.getsource(f) for f in (native.build_simulation,native.run_until_settled,
                       native.project,native.measure_column,native.matrix_diagnostics))
    if hashlib.sha256(identity.encode()).hexdigest()!=reference['implementation_sha256']:
        raise ValueError('The archived native four-port implementation has changed.')
    notes=('The four external ports enclose two finite-height silicon directional couplers. The native '
           'Meep CPU solver computes an independent straight reference and a device run per input. '
           'The default takes all four inputs. One run can take hours. Use MEEP_PYTHON to select the '
           'local Meep 1.35 environment in environment-meep.yml. Run python fullwave.py --workers 2 or '
           'open fullwave.ipynb in a local Python 3.11 kernel. A completed or interrupted output resumes '
           'only when its physical settings and native implementation match. To run one input, choose '
           '--launch left_lower and a different output directory. The default measures all 48 original '
           'signed coefficients at the four physical planes. After propagation it reads the original native E/H arrays and measures each port in the same fresh serial Meep basis used for the reference. signed-port-review.json contains those complex coefficients and the earlier inline comparator. The comparison is applied only to the '
           'unchanged study. solver-project.json contains the actual extruded mask polygons, materials, '
           'cell and ports. The supplied design.gds records the original drawn layout. '
           'After a complete four-port result, the supplied scripts/measure_hierarchy_field.py can '
           'independently reacquire the center-plane Ey field with the original left_lower source. '
           'Run it from this directory with PYTHONPATH=. in the native Meep interpreter.\n')
    nb=_notebook([_cell('markdown','# Full-wave four-port circuit\n\n'+notes,'physics'),
                  _cell('code',"from pathlib import Path\nfrom fullwave import run\n"
                        "OUTPUT=Path('native-output')\nWORKERS=1\nLAUNCH=None\n"
                        "RESULT=run(OUTPUT,workers=WORKERS,launch=LAUNCH)\nRESULT\n",'real-solver')])
    files={'README.md':notes.encode(),'fullwave.py':(root/'scripts/run_placed_mask.py').read_bytes(),
           'fullwave.ipynb':nb,'solver-project.json':(json.dumps(original['study'],indent=2)+'\n').encode(),
           'native-reference.json':(json.dumps(reference,indent=2)+'\n').encode(),'backend/__init__.py':b'',
           'scripts/__init__.py':b'','design.gds':(fixture/'design.gds').read_bytes()}
    for name in ('backend/calibrated_geometry.py','scripts/calibrate_multiport.py','scripts/calibration_checkpoint.py',
                 'scripts/measure_hierarchy_field.py','scripts/project_hierarchy_native_fields.py','environment-meep.yml','environment-meep-linux-64.lock',
                 'LICENSE','docs/licenses/MEEP-GPL-2.0.txt'):
        files[name]=(root/name).read_bytes()
    files['manifest.json']=(json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in files.items()},indent=2)+'\n').encode()
    stream=BytesIO()
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        for filename,content in files.items():
            archive.writestr(filename,content)
    return stream.getvalue()

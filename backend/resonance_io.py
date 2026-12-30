"""Bounded native data adapters and portable exports for spectral feature inspection."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile
import zlib

from .resonance import SKIND, inspect_spectrum, normalize_spectrum
from .runtime import ROOT


def _catalog():
    # Keep the entire original JSON including the native valid-bin masks.
    path = ROOT/'examples/measured-ring-powers.json.gz'
    try:
        with gzip.open(path, 'rb') as f:
            data = f.read(88247)
    except (OSError,EOFError,zlib.error) as exc:
        raise ValueError('Cannot read the archived ring data.') from exc
    if len(data) != 88246 or hashlib.sha256(data).hexdigest() != '6e7bbc5b07c9c3c9680e7d222e9a14dd175d904131680cbca604eaa0f943113c':
        raise ValueError('Recorded ring spectra or masks changed.')
    return json.loads(data)


def recorded_catalog():
    return [{'id': key, 'label': row['source']['label'], 'channels': list(row['channels']),
             'sample_count': len(row['wavelength_um'])} for key, row in _catalog().items()]


def recorded_spectrum(case, channel='drop'):
    catalog = _catalog()
    if case not in catalog or channel not in catalog[case]['channels']:
        raise ValueError('Choose a registered ring measurement and one of its measured channels.')
    row = catalog[case]
    return normalize_spectrum({'schema': SKIND, 'schema_version': 1, 'wavelength_um': row['wavelength_um'],
                               'power': row['channels'][channel], 'source': {**row['source'], 'channel': channel},
                               **({'valid_bin': row['valid_bin']} if 'valid_bin' in row else {})})


def modal_spectrum(directory, channel='S21'):
    from .circuit_models import model_from_job
    indices = {'S11': (0,0), 'S21': (1,0), 'S12': (0,1), 'S22': (1,1)}
    if channel not in indices:
        raise ValueError('Choose a finite-height modal channel S11, S21, S12 or S22.')
    model = model_from_job(directory)
    i,j = indices[channel]
    power = [abs(complex(real[i][j],imag[i][j]))**2 if valid else None
             for valid, real, imag in zip(model['valid_bin'],model['s_real'],model['s_imag'],strict=True)]
    return normalize_spectrum({'schema': SKIND, 'schema_version': 1, 'wavelength_um': model['wavelength_um'],
                               'power': power, 'valid_bin': model['valid_bin'], 'source': {**model['source'],
                               'channel': channel, 'qualification': 'Certified modal S power and propagation mask from the native run.'}})


def inspection_bundle(document, kind='peak'):
    from . import resonance
    from .reproduce import _cell, _notebook
    result = inspect_spectrum(document, kind)
    def encode(doc):
        return (json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
    raw = encode(document)
    manifest = {'input_sha256': hashlib.sha256(raw).hexdigest(), 'kind': kind}
    run = """from pathlib import Path
import hashlib
import json
from resonance import inspect_spectrum

raw = Path('spectrum.json').read_bytes()
control = json.loads(Path('manifest.json').read_bytes())
report = inspect_spectrum(json.loads(raw), control['kind'])
reference = json.loads(Path('reference.json').read_bytes())
if hashlib.sha256(raw).hexdigest() == control['input_sha256'] and report['kind'] == reference['kind']:
    if report != reference:
        raise ValueError('The recomputed spectral measurements differ from the saved result.')
print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
"""
    cells = [_cell('markdown', '# Measured spectral resonances\n\nEvaluate the supplied native optical power, sample qualification, crossing brackets and sampling limits. Edit spectrum.json or the peak/dip choice in manifest.json and run again.', 'scope'),
             _cell('code', run, 'inspect-samples')]
    content = {'spectrum.json':raw,'manifest.json':encode(manifest),'reference.json':encode(result),
               'resonance.py':Path(resonance.__file__).read_bytes(),'run.py':run.encode(),
               'inspection.ipynb':_notebook(cells),'LICENSE':(ROOT/'LICENSE').read_bytes(),
               'README.md':b'Run python run.py from this directory using Python 3.11 or later. The calculation uses only its standard library. For Jupyter, select a local Python kernel and run all cells in inspection.ipynb.\n'}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for name, data in content.items():
            out.writestr(name, data)
    return stream.getvalue()

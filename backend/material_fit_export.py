"""Package a self-contained measured material fit with editable samples, diagnostics and numerical source."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pydantic
from .material_fit import FitRequest, fit_optical_table
from .geometry_draft import evaluate_material


# Only compare to the frozen, source-specific fits. The 740–840 nm Green
# compilation has a different identity from the 800–960 nm Studio example.
_EVIDENCE = Path(__file__).resolve().parents[1]/'docs/verification'
_WANG = '572d8868e1a4d03616b41d73e75b71d77c775fd3a537cd4b90663386900a7b1c'
_ISFH = 'be7861baa7ffca9acdd0d7263b6ebb2bd985f6e9b0030e0932deb7670fb928a7'
_SOURCES = {
    '12e0ba7cc437cfa89071f3056a689193ce977abeaa23185cdf209a26ffccd124': 'schinke',
    'e9048c8f989c60bcf50305a26fa1e9de7ad4923bf753e2a1781665aa57fccb35': 'jellison',
    '3df41c6901f1cec39780f05ba915b38e71ec7695ed59b219133171533d7017d8': 'green',
}


def _verify_model(report, frozen, nm, predicted):
    """Use the same numerical equivalence tolerances as the portable replay."""
    material = report['material']
    def coefficients(model):
        return [model['epsilon_inf'], *(p[k] for p in model['poles']
                for k in ('delta_epsilon','resonance_per_um','gamma_per_um'))]
    def same(a,b):
        return len(a)==len(b) and np.allclose(a,b,rtol=1e-7,atol=1e-10)
    training = [s['wavelength_um'] for s in report['samples'] if not s['held_out']]
    archived = dict(material,epsilon_inf=frozen['epsilon_inf'],poles=frozen['poles'])
    if (any(report[k]!=frozen[k] for k in ('table_sha256','qualified','checks'))
            or training != [w/1000 for w in frozen['trained_nm']]
            or material['valid_band_um'] != [training[0],training[-1]]
            or not same([evaluate_material(archived,w/1000)['k'] for w in nm],predicted)
            or not same([evaluate_material(material,w/1000)['k'] for w in nm],predicted)):
        raise ValueError('The computed material differs from the model in the transfer study.')
    # Two fits may agree in extinction at every probe while differing in a pole.
    # Keep the numerical identity test separate from access to historical data.
    return same(coefficients(material),coefficients(frozen))


def with_qualification(report, files=None):
    """Attach evidence to the fit report, leaving solver inputs and holdout gates unchanged."""
    source = _SOURCES.get(report['table_sha256'])
    refined = (report['method'],report['weighting']) == ('continuous-variable-projection','absolute-and-relative')
    fixed = (report['method'],report['weighting']) == ('fixed-dictionary','absolute')
    q = dict(band_um=report['material']['valid_band_um'],series=[],
             scope='Held-out limits test interpolation in the source table. Use only within the measured band.',
             state='no_record',message='No matching external extinction check for these inputs and fit settings.')
    result = dict(report,qualification=q)
    if (not source or not (refined or (fixed and source=='green')) or report['max_poles']!=2
            or report['limits']!={'max_abs_n':.01,'max_abs_k':.0005,'max_relative_k':.15}):
        if source in ('schinke','jellison'):
            q['message'] += (' The archived study of this table used refined continuous frequencies, '
                             'absolute and relative weighting, two allowed poles and the default limits.')
        if report['table_sha256']=='b49277190d619d754d75c58f2d23a992afb97f1da892bdc290c44bf0f01062c4':
            q['message'] += ' The Green transfer study used a different source grid covering 740–840 nm.'
        return result
    evidence = {}
    def read(name,digest):
        raw = (_EVIDENCE/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Transfer record failed its integrity check.')
        evidence['docs/verification/'+name] = raw
        return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)

    def series(label, study, nm, k, scores):
        rows = [dict(nm=w,predicted_k=value,central=all(a),both_endpoints=all(b))
                for w,value,a,b in zip(nm,k,scores['central_absolute_relative'],scores['both_endpoints'],strict=True)]
        return dict(label=label,doi=study['doi'],rows=rows,central=scores['joint'],
                    endpoints=scores['throughout'],max_abs_k=scores['max_absolute'],
                    max_relative_k=scores['max_relative'])
    checks = []
    matched = True
    try:
        if source in ('schinke','jellison'):
            wang = read('silicon-transfer-295.json.gz',_WANG)
            read('silicon-transfer-295-protocol.json',wang['protocol'])
            name = 'silicon-295K.json' if source=='schinke' else 'jellison-room-temperature.json'
            case = wang['transfer'][name]
            k = case['scores']['predicted_k']
            matched &= _verify_model(report,case['fit'],case['nm'],k)
            checks.append(series('Wang · 295 K',wang,case['nm'],k,case['scores']))
        if source in ('green','jellison'):
            isfh = read('silicon-midpoints.json.gz',_ISFH)
            read('silicon-midpoints-protocol.json',isfh['protocol'])
            forecast = read('silicon-midpoints-forecast.json.gz',isfh['forecast'])
            if forecast['protocol']!=isfh['protocol']:
                raise ValueError('Unmatched forecast.')
            key = source+('_refined' if refined else '_fixed')
            case = forecast['forecasts'][key]
            matched &= _verify_model(report,case['fit'],forecast['nm'],case['k'])
            for group,label in (('single_wafer','745–825 nm'),('wafer_change','835 nm extension')):
                nm = isfh[group]['nm']
                k = [case['k'][forecast['nm'].index(w)] for w in nm]
                checks.append(series('ISFH · 295 K · '+label,isfh,nm,k,isfh[group]['models'][key]))
    except (OSError,ValueError):
        q.update(state='unverified',message='External results withheld. The records or the fitted response could not be verified.')
        return result
    if matched:
        q.update(state='matched',series=checks,
                 message='External checks cover extinction k at the listed wavelengths only. '
                         'They do not establish n, temperature dependence or transfer to another specimen.')
    else:
        q.update(state='unverified',archived_series=checks,
                 message='The local coefficients differ from the registered fit. '
                         'External scores describe the archived fit only. The local fit remains unverified.')
    if files is not None:
        files.update(evidence)
    return result


def fit_bundle(request):
    spec = FitRequest.model_validate(request)
    evidence = {}
    reference = with_qualification(fit_optical_table(spec),evidence)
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
    files.update(evidence)
    for module in ('material_fit','material_fit_refinement','material_fit_export','geometry_draft'):
        files['backend/'+module+'.py']=(root/(module+'.py')).read_bytes()
    code = """from pathlib import Path
import hashlib
import json
import numpy as np
from backend.material_fit import fit_optical_table
from backend.material_fit_export import with_qualification

ROOT = Path(__file__).resolve().parent

def replay(inputs=None):
    manifest = json.loads((ROOT/'manifest.json').read_bytes())
    for name, expected in manifest['sha256'].items():
        if name == 'inputs.json' and inputs is not None:
            continue
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Changed original file: '+name)
    value = json.loads((ROOT/'inputs.json').read_bytes()) if inputs is None else inputs
    report = with_qualification(fit_optical_table(value))
    saved = json.loads((ROOT/'reference.json').read_bytes())
    match = (report['table_sha256']==saved['table_sha256'] and report['method']==saved['method']
             and report['qualification']==saved['qualification']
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
    q=result['qualification']
    def counts(series):
        return [dict(source=s['label'],central_pass=s['central'],both_endpoints_pass=s['endpoints'],
                     total=len(s['rows'])) for s in series]
    print(json.dumps({'matches_saved_fit':match,'qualified':result['qualified'],'scope':q['scope'],
                      'held_out_errors':result['held_out_errors'],'external_k':q['message'],
                      'transfer_counts':counts(q['series']),
                      'archived_transfer_counts':counts(q.get('archived_series',[]))}))
    if args.inputs is None and not match: raise SystemExit(1)
"""
    files['replay.py'] = code.encode()
    cells = [
        {'id':'scope','cell_type':'markdown','metadata':{},'source':'# Measured material fit\nRecompute the passive fit from the original training wavelengths. Compare the measured and fitted n and k at every held-out wavelength.'},
        {'id':'fit','cell_type':'code','metadata':{},'source':"from replay import replay\nresult, matches = replay()\nassert matches\nprint(result['method'], result['qualified'], result['held_out_errors'])",'execution_count':None,'outputs':[]},
        {'id':'held','cell_type':'code','metadata':{},'source':"for s in result['samples']:\n    if s['held_out']:\n        print(s['wavelength_um'], s['n'], s['fit_n'], s['k'], s['fit_k'])",'execution_count':None,'outputs':[]}]
    wafer = (' Wang used different wafers at 820 and 840 nm. The 830 nm assignment is uncertain. '
             'Historical descriptions and the single_wafer key assumed a switch at 840 nm.'
             if 'docs/verification/silicon-transfer-295.json.gz' in evidence else '')
    cells += [
        dict(id='external',cell_type='markdown',metadata={},source="""## Transfer to other silicon measurements
The qualified flag applies to the source table alone. External scores use the recorded model after verifying its inputs, poles and predicted extinction. Central and expanded endpoint checks each require both |Δk| ≤ 0.0005 and relative error ≤ 15%. Wavelengths may share uncertainty. The ISFH extension is reported separately."""+wafer),
        dict(id='scores',cell_type='code',metadata={},execution_count=None,outputs=[],source="""q=result['qualification']
print(q['scope'],q['band_um'],'µm')
print(q['message'])
for series in q['series']+q.get('archived_series',[]):
    print(series['label'], series['doi'])
    print('nm, predicted k, central, both endpoints')
    for row in series['rows']:
        print(row['nm'],row['predicted_k'],row['central'],row['both_endpoints'])""")]
    files['replay.ipynb']=encode({'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':cells})
    files['README.md']=('Install the two pinned numerical dependencies from requirements.txt. Run python replay.py or execute replay.ipynb locally. '
         'To explore another input, copy inputs.json, edit the copy, and run python replay.py --inputs copy.json --output result.json. '
         'The qualified flag covers source-table holdouts only. Transfer counts give source, central passes, passes at both uncertainty endpoints and total. '
         'If coefficients differ, archived_transfer_counts and archived_series apply only to the registered historical model. '
         'When available, reference.json contains pointwise external extinction checks. Their protocols and results are under docs/verification.'
         +wafer+' Data provenance and any declared license appear in inputs.json. The film simulation has its own native simulation export.\n').encode()
    files['manifest.json']=encode({'schema':'isophotonix-material-fit-export-v1','sha256':{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}})
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
    return stream.getvalue()

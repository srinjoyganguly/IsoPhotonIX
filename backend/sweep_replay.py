"""Restore and rerun the exact recorded source of a completed local parameter sweep."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def _canonical_hash(value):
    payload=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def check_plan_identity(plan_hash, study_id, axes, sampling, cases):
    if not cases or [c['index'] for c in cases]!=list(range(len(cases))):
        raise ValueError('A complete sweep requires each ordered case exactly once.')
    identity=[study_id,axes,[c['project_sha256'] for c in cases],[c['config_sha256'] for c in cases]]
    if sampling.get('kind')!='cartesian':
        identity.append(sampling)
    if _canonical_hash(identity)!=plan_hash:
        raise ValueError('The sweep axes, sampling, study ID or ordered case hashes differ from its registered plan.')


def check_case_inputs(axes, case, project, config, origin):
    if (_canonical_hash(project)!=case['project_sha256'] or _canonical_hash(config)!=case['config_sha256']
            or origin['sha256']!=case['project_sha256'] or project['id']!=origin['id']):
        raise ValueError('Sweep provenance differs from its saved physical project or solver configuration.')
    studies=[row for row in project['studies'] if row['id']==origin['study_id']]
    if len(studies)!=1 or len(axes)!=len(case['coordinates']):
        raise ValueError('Sweep coordinates or selected project study are inconsistent.')
    scene=project['geometry']
    for axis,coordinate in zip(axes,case['coordinates'],strict=True):
        name=axis['parameter']
        selected=axis.get('objects',[])
        if type(coordinate) not in (float,int):
            raise ValueError('A sweep coordinate must be a physical numerical value.')
        if not selected:
            actual=[studies[0]['settings'].get(name)]
        elif name.startswith('component.'):
            targets={item['id']:item for item in scene.get('components',[])}
            actual=[targets[key]['parameters'].get(name.split('.',1)[1]) for key in selected]
        else:
            targets={item['id']:item for item in scene['objects']}
            actual=[]
            for key in selected:
                value=targets[key]
                for part in name.split('.'):
                    value=value[part]
                actual.append(value)
        expected=coordinate%360 if name=='rotation_deg' else coordinate
        if any(type(v) not in (int,float) or v!=expected for v in actual):
            raise ValueError(f'Sweep coordinate {name} differs from the value in its physical project.')


def restore(case, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name, checksum in case['files'].items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts or
                name != str(relative) or '\\' in name or ':' in name):
            raise ValueError('Unexpected case file path.')
        if len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
            raise ValueError('Invalid source-object identifier.')
        source = ROOT/'objects'/checksum
        if source.is_symlink() or not source.is_file():
            raise ValueError('Missing or indirect source object.')
        target = destination.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        check = hashlib.sha256()
        with source.open('rb') as inp, target.open('xb') as out:
            while chunk := inp.read(1024*1024):
                check.update(chunk)
                out.write(chunk)
        if check.hexdigest() != checksum:
            raise ValueError(f'Archive checksum failed for {name}.')


def run(output, indices=None, restore_only=False):
    manifest = json.loads((ROOT/'sweep.json').read_bytes())
    cases = manifest['cases']
    selected = list(range(len(cases))) if indices is None else indices
    if not selected or len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < len(cases) for i in selected):
        raise ValueError('Select distinct case indices from the manifest.')
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    report = []
    for i in selected:
        case = cases[i]
        path = output/f'case-{i:02d}'
        restore(case, path)
        origin=json.loads((path/'project-origin.json').read_bytes())
        check_plan_identity(manifest['plan_sha256'],origin['study_id'],manifest['axes'],manifest.get('sampling',{'kind':'cartesian'}),cases)
        check_case_inputs(manifest['axes'],case,json.loads((path/'project.json').read_bytes()),json.loads((path/'config.json').read_bytes()),origin)
        row = {k: case[k] for k in ('index','coordinates','job_id','config_sha256','project_sha256')}
        if not restore_only:
            subprocess.run([sys.executable, 'study.py', '--output', 'computed'], cwd=path, check=True)
            check = json.loads((path/'computed/reproduction-check.json').read_bytes())
            row['reproduction'] = {k: check.get(k) for k in
                                   ('physical_results_passed','versions_match','recorded_implementation_preserved')}
            if not all(row['reproduction'].values()):
                raise ValueError(f'Case {i} failed its recorded numerical or source checks.')
        report.append(row)
        (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def plot_power(output, order=0, direction='t', parameter='S21'):
    """Plot measured native wavelengths for each case; missing or invalid samples remain gaps."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    output = Path(output)
    rows = json.loads((output/'summary.json').read_bytes())
    values = {}
    label = None
    for j, row in enumerate(rows):
        folder = output/f"case-{row['index']:02d}"/'computed'
        config = json.loads((folder/'config.json').read_bytes())
        if config['study_type'] in ('periodic-te','periodic-tm'):
            if direction not in ('r','t'):
                raise ValueError('Select r for reflection or t for transmission.')
            with np.load(folder/'arrays.npz') as a:
                selected = np.flatnonzero(a['orders'] == order)
                if not len(selected):
                    raise ValueError('The requested order is outside the acquired basis.')
                power = a['power_'+direction][:,selected[0]]
                coordinates = a['wavelength_um']
                valid = a['valid_bin']
            label = f'{direction.upper()} order {order}'
        elif config['study_type'] in ('waveguide-ports-3d','taper-ports-3d'):
            if parameter not in ('S11','S21','S12','S22'):
                raise ValueError('Choose S11, S21, S12 or S22.')
            with np.load(folder/'sparameters.npz') as a:
                power = abs(a['s'][:,int(parameter[1])-1,int(parameter[2])-1])**2
                coordinates = a['wavelength_um']
                valid = a['valid_bin']
            label = parameter
        else:
            continue
        for wl, p, ok in zip(coordinates, power, valid):
            values.setdefault(float(wl), np.full(len(rows), np.nan))[j] = p if ok else np.nan
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    for wl, points in sorted(values.items()):
        ax.plot(range(len(rows)), points, 'o', label=f'{wl:.6g} µm')
    ax.set_xticks(range(len(rows)), [' × '.join(f'{v:g}' for v in r['coordinates']) for r in rows], rotation=30)
    ax.set(xlabel='Sweep coordinates (axis order in sweep.json)', ylabel=f'{label} · normalized power')
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.legend(title='Native wavelength', loc='best')
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('sweep-output'), help='new directory')
    parser.add_argument('--case', action='append', type=int, dest='indices', help='zero-based case, repeatable')
    parser.add_argument('--restore-only', action='store_true', help='extract editable cases without a solve')
    args = parser.parse_args()
    run(args.output, args.indices, args.restore_only)

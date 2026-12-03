"""Compare an installed CLI, a Studio export and a prior independent native FDFD acquisition."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(python, site, original, browser, job, baseline):
    python, site, original, browser, job, baseline = (p.absolute() for p in (python, site, original, browser, job, baseline))
    if not (site / 'isophotonix' / '__init__.py').is_file():
        raise ValueError('Choose the installed wheel site, separate from the source checkout.')
    env = {**os.environ, 'PYTHONPATH': str(site), 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    with tempfile.TemporaryDirectory(prefix='isophotonix-fdfd-cli-') as temp:
        work = Path(temp)
        def run(*arguments, success=True):
            result = subprocess.run([python, '-m', 'isophotonix', 'diffraction', *arguments], cwd=work,
                                    capture_output=True, text=True, env=env, timeout=45)
            if success != (result.returncode == 0):
                raise ValueError(result.stdout + result.stderr)
            return result
        edited = read(browser / 'edited-project.json')
        source = read(original)
        source_study = next(s for s in source['studies'] if s['settings']['study_type'] == 'periodic-te')
        derived = next(s for s in edited['studies'] if s['settings']['study_type'] == 'periodic-fdfd')
        controls = ('--study-id', source_study['id'], '--cells-per-period', str(derived['settings']['cells_per_period']), '--target', 'fdfd/cpu')
        saved = work / 'combined.json'
        run('fdfd-project', original, *controls, '-o', saved)
        assert read(saved) == edited and source['geometry'] == edited['geometry']
        rejected = work / 'rejected.json'
        failure = run('fdfd-project', saved, *controls, '-o', rejected, success=False)
        assert 'already contains' in failure.stderr + failure.stdout and not rejected.exists()
        exported = work / 'data.json'
        run('spectrum', job, '-o', exported)
        assert read(exported) == read(browser / 'response.json')
        before = int(subprocess.check_output(['du', '-s', '-B1', work], text=True).split()[0])
    assert not work.exists()
    assert read(job/'config.json') == read(baseline/'config.json')
    with np.load(job/'arrays.npz', allow_pickle=False) as live, np.load(baseline/'arrays.npz', allow_pickle=False) as native:
        assert set(live.files) == set(native.files)
        differences = {}
        for key in sorted(live.files):
            a, b = live[key], native[key]
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
            if a.dtype.kind in 'biu':
                np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-11, equal_nan=True)
            use = np.isfinite(a)
            differences[key] = float(np.max(abs(a[use].astype(complex)-b[use]), initial=0))
    return {'procedure': 'scripts/check_fdfd_cli_parity.py', 'job_id': job.name, 'study_id': derived['id'],
            'installed_project_matches_studio': True, 'duplicate_rejected_without_file': True,
            'installed_spectrum_matches_studio': True, 'independently_acquired_config_matches': True,
            'studio_arrays_sha256': digest(job/'arrays.npz'), 'prior_native_arrays_sha256': digest(baseline/'arrays.npz'),
            'native_max_absolute_by_array': differences, 'native_eligibility_identical': True, 'native_absolute_tolerance': 1e-11,
            'temporary_allocated_before_cleanup_bytes':before, 'temporary_allocated_after_cleanup_bytes':0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('python','site','original','browser','job','baseline','receipt'):
        parser.add_argument('--'+argument, type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.python,args.site,args.original,args.browser,args.job,args.baseline)
    args.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))

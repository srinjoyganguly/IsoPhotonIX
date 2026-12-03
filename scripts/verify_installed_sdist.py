"""Exercise a trusted locally built source archive in disposable, offline install and test directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

try:
    from scripts.check_sdist_contents import audit_archive
except ModuleNotFoundError:
    from check_sdist_contents import audit_archive
ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(cmd, cwd, env, timeout=120):
    result=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True,timeout=timeout)
    if result.returncode:
        raise ValueError(f'{Path(str(cmd[0])).name} exited {result.returncode}: '+(result.stdout+result.stderr)[-1900:])
    return result.stdout+result.stderr


def allocated(path):
    return int(subprocess.check_output(['du','-s','-B1',str(path)],text=True).split()[0])


def run(archive,reference,wheelhouse,checkout,history_checkout=None):
    archive,reference,wheelhouse,checkout=(p.resolve() for p in (archive,reference,wheelhouse,checkout))
    report=audit_archive(archive,checkout)
    report.update(reference_wheel_bytes=reference.stat().st_size,reference_wheel_sha256=digest(reference))
    base_env={**os.environ,'PIP_NO_INDEX':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1',
              'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','JAX_PLATFORMS':'cpu'}
    external_workers = [k for k in base_env if k.startswith('ISOPHOTONIX_') and k.endswith('_PYTHON')]
    for name in ('PYTHONPATH','MEEP_PYTHON','FDTDX_PYTHON','BEAMZ_PYTHON','MPB_PYTHON','PHOTONICS_DATA_DIR',*external_workers):
        base_env.pop(name,None)
    with TemporaryDirectory(prefix='isophotonix-sdist-install-') as temp:
        work=Path(temp);start=allocated(work)
        with tarfile.open(archive) as t:
            t.extractall(work,filter='data')
        project=next(path for path in work.iterdir() if path.is_dir())
        app_env={**base_env,'PYTHONPATH':str(project/'src')+os.pathsep+str(project),'ISOPHOTONIX_DATA_DIR':str(work/'state')}
        log=invoke([sys.executable,'-m','unittest','discover','-s','tests','-v'],project,app_env)
        if 'OK' not in log or not (ran:=re.search(r'Ran (\d+) tests?',log)):
            raise ValueError('Source regression suite did not finish.')
        skips=int(item[1]) if (item:=re.search(r'OK \(skipped=(\d+)\)',log)) else 0
        report['source_tests']={'collected':int(ran[1]),'passed':int(ran[1])-skips,'skipped':skips,
                                'skip_evidence':[s.partition(' ... skipped ')[2] for s in log.splitlines() if ' ... skipped ' in s]}
        wheel_dir=work/'wheel';wheel_dir.mkdir()
        invoke([sys.executable,'-m','pip','wheel','--no-index','--no-deps','--no-build-isolation',
                '-w',str(wheel_dir),str(archive)],work,base_env)
        rebuilt=next(wheel_dir.glob('*.whl'))
        with ZipFile(rebuilt) as local,ZipFile(reference) as expected:
            files=set(local.namelist())
            if files!=set(expected.namelist()):
                raise ValueError('Rebuilt wheel has a different file list than its verified reference.')
            changed=[k for k in files if local.read(k)!=expected.read(k)]
            if changed:
                raise ValueError('Rebuilt wheel files differ: '+', '.join(changed[:8]))
        report['wheel_from_sdist']={'identical_uncompressed_files':len(files),'bytes':rebuilt.stat().st_size,
                                    'sha256':digest(rebuilt),'archive_byte_identical':digest(rebuilt)==digest(reference)}
        environment=work/'venv'
        invoke([sys.executable,'-m','venv',str(environment)],work,base_env)
        python=environment/'bin/python';cli=environment/'bin/isophotonix'
        invoke([python,'-m','pip','install','--no-index','--find-links',str(wheelhouse),str(rebuilt)],work,base_env)
        assert 'No broken requirements found' in invoke([python,'-m','pip','check'],work,base_env)
        env={**base_env,'ISOPHOTONIX_DATA_DIR':str(work/'fresh-state')}
        for command in ([cli,'project','new','--name','Source archive test','-o',str(work/'project.json')],
                        [cli,'project','validate',str(work/'project.json')],
                        [cli,'resonances','recorded','ansys-r20-dense','-o',str(work/'power.json')],
                        [cli,'resonances','inspect',str(work/'power.json'),'-o',str(work/'measurement.json')]):
            invoke(command,work,env)
        periodic=work/'tooth.json'
        combined=work/'per-method.json'
        invoke([cli,'diffraction','example','--polarization','te','--device','cpu','-o',str(periodic)],work,env)
        invoke([cli,'diffraction','fdfd-project',str(periodic),'--study-id','diffraction-1','--cells-per-period','64',
                '--target','fdfd/cpu','-o',str(combined)],work,env)
        options=json.loads(invoke([cli,'project','recommend',str(combined),'--quantity','diffraction'],work,env))
        admitted=[r['study_id'] for r in options['routes'] if r['status']=='saved-admitted']
        assert admitted==['diffraction-1','fdfd-1'] and options['solver_started'] is False
        value=json.loads((work/'measurement.json').read_bytes())
        assert value['sample_count']==1081 and value['unverified_samples']==1081
        report['normal_entrypoints']={'pip_check':True,'native_worker_execution_requested':False,
                                      'new_and_validate_local_project':True,'offline_diffraction_recommendations':admitted,'inspected_real_ring_samples':value['sample_count']}
        if history_checkout is not None:
            historical_report = work/'history.json'
            invoke([python, project/'scripts/verify_installed_history.py',
                    '--history-checkout', str(history_checkout.resolve()),
                    '--proof', str(project/'docs/verification/archived-component-analyses.json'),
                    '--output', str(historical_report)], work, env)
            report['installed_historical_inputs_and_routes'] = json.loads(historical_report.read_bytes())
        report['temporary_allocated_bytes_before']=start
        report['temporary_allocated_bytes_before_cleanup']=allocated(work)
    report['temporary_allocated_bytes_after_cleanup']=0
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','reference-wheel','wheelhouse','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--checkout',type=Path,default=ROOT)
    parser.add_argument('--history-checkout', type=Path, help='Optional full-history checkout for an offline wheel catalog/ledger/phase acceptance.')
    args=parser.parse_args()
    result=run(args.archive,args.reference_wheel,args.wheelhouse,args.checkout,args.history_checkout)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

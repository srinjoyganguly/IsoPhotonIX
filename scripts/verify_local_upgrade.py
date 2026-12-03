"""Exercise both distribution names and preserve saved data through offline wheel upgrades."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocated(path):
    return int(subprocess.check_output(['du','-s','-B1',str(path)],text=True).split()[0])


def verify(args):
    root=Path(__file__).resolve().parents[1]
    source=root/'examples/finite-waveguide-3d.json'
    wheels=[p.resolve() for p in (args.old,args.previous,args.candidate)]
    wheelhouse=args.wheelhouse.resolve()
    result={'procedure':'scripts/verify_local_upgrade.py','offline':True,
            'wheels':[{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p)} for p in wheels]}
    with tempfile.TemporaryDirectory(prefix='isophotonix-product-upgrade-') as temporary:
        stage=Path(temporary)
        state=stage/'state';runs=state/'runs';runs.mkdir(parents=True)
        saved=runs/'historical-waveguide.json';saved.write_bytes(source.read_bytes())
        protected=state/'datasets'/'user-notes';protected.parent.mkdir();protected.write_text('Local user-owned project notes.')
        original={p.name:digest(p) for p in (saved,protected)}
        env={k:v for k,v in os.environ.items() if k not in {'PYTHONPATH','VIRTUAL_ENV','PIP_TARGET','PIP_PREFIX','MEEP_PYTHON','FDTDX_PYTHON'}}
        env.update(XDG_DATA_HOME=str(stage/'xdg'),ISOPHOTONIX_DATA_DIR=str(state),PIP_NO_INDEX='1',
                   PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_CACHE_DIR='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        def run(*argv):
            p=subprocess.run(list(map(str,argv)),cwd=stage,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if p.returncode:raise RuntimeError('Failed: '+str(argv[0])+' ... '+str(p.returncode)+'\n'+p.stdout[-3500:])
            return p.stdout
        stage_before=allocated(stage)
        prefix=stage/'.venv'
        run(sys.executable,'-m','venv','--without-pip',prefix)
        py=prefix/'bin/python';pip=[sys.executable,'-m','pip','--python',str(py)]
        def install(w):
            run(*pip,'install','--no-compile','--no-index','--find-links',wheelhouse,w)
            return run(*pip,'check').strip()
        legacy=prefix/'bin/photonics-workbench';current=prefix/'bin/isophotonix'
        checks=[install(wheels[0])];run(legacy,'--help');run(*pip,'uninstall','-y','photonics-workbench')
        assert not legacy.exists()
        checks.append(install(wheels[1]));run(current,'--help');run(legacy,'--help')
        checks.append(install(wheels[2]));current_help=run(current,'--help');assert run(legacy,'--help')==current_help
        assert 'guided-modes' in current_help and 'datasets' in current_help
        result['pip_check']=checks
        result['distribution_version']=run(py,'-c',"from importlib.metadata import version;print(version('isophotonix'))").strip()
        result['installed_compatibility_import']=run(py,'-c',"import photonics_workbench,isophotonix;print(photonics_workbench.__name__,isophotonix.__name__)").strip()
        physical=json.loads(saved.read_text())
        new=stage/'migrated.json'
        run(current,'project','import',saved,'-o',new)
        native=json.loads(run(py,'-c',
            "import json,sys;from isophotonix.project import read_project;print(json.dumps(read_project(sys.argv[1]).compile().model_dump()))",new))
        assert native==physical
        result['native_historical_config_preserved']=True
        result['cleanup_safeguards']=json.loads(run(py,root/'scripts/verify_installed_scratch.py',state,current))
        public=Path(run(py,'-c',"from isophotonix._resources import application_root;print(application_root())").strip())
        with ZipFile(wheels[2]) as archive:
            app=[n for n in archive.namelist() if n.startswith('isophotonix/_app/') and not n.endswith('/')]
            for n in app:
                installed=public/n.removeprefix('isophotonix/_app/')
                assert installed.is_file() and hashlib.sha256(archive.read(n)).hexdigest()==digest(installed),n
            names=[n.lower() for n in archive.namelist()]
            assert not any('handoff' in n or n.endswith(('.pem','.key','.docx')) or '/.local/' in n or '/runs/' in n for n in names)
            result['packaged_application_files_verified']=len(app)
            members=[n for n in archive.namelist() if not n.endswith(('/','.dist-info/RECORD'))]
            for n in members:
                entry=public.parents[1]/n
                assert entry.is_file() and hashlib.sha256(archive.read(n)).hexdigest()==digest(entry),n
            result['all_non_record_wheel_members_verified']=len(members)
            local_home=(str(Path.home().resolve())+'/').encode()
            for name in members:
                if name.lower().endswith(('.py','.json','.md','.js','.html','.txt','.ipynb')):
                    assert local_home not in archive.read(name),name
            result['no_build_host_home_in_text_resources']=True
        assert original=={p.name:digest(p) for p in (saved,protected)}
        result['unchanged_user_files']=original
        result['allocated_bytes_before_install']=stage_before
        result['allocated_bytes_before_cleanup']=allocated(stage)
        result['temporary_install_cleaned']=False
    assert not Path(temporary).exists()
    result['temporary_install_cleaned']=True
    result['allocated_bytes_after_cleanup']=0
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('old','previous','candidate','wheelhouse','receipt'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    receipt=verify(args)
    args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

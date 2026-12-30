"""Build a local wheel and source distribution twice, and reproduce the wheel offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def command(args, cwd, env):
    # Pip extracts LICENSE under the inherited umask. Setuptools copies that
    # mode verbatim to the wheel. Match the sdist's 0644 files in the private
    # build directory, without changing the caller's permissions or output files.
    result=subprocess.run([sys.executable,*args],cwd=cwd,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,umask=0o022 if os.name=="posix" else -1)
    if result.returncode:
        raise RuntimeError(result.stdout[-6000:])


def pair(scratch, name, root, env):
    area=scratch/name
    output=area/'out'
    egg=area/'egg'
    output.mkdir(parents=True)
    egg.mkdir()
    command(['setup.py','-q','build','--build-base',str(area/'build'),
             'egg_info','--egg-base',str(egg),'bdist_wheel','--bdist-dir',str(area/'wheel-stage'),
             '-d',str(output),'sdist','-d',str(output)],root,env)
    files={p.name:p for p in output.iterdir()}
    if len(files)!=2 or sum(p.suffix=='.whl' for p in files.values())!=1 or sum(p.name.endswith('.tar.gz') for p in files.values())!=1:
        raise RuntimeError('Expected exactly one wheel and one source distribution.')
    return files


def verify(output, epoch):
    if not 315532800<=epoch<=2**32-1:
        raise ValueError('Select a SOURCE_DATE_EPOCH representable by both ZIP and gzip (1980 or later).')
    env={**os.environ,'SOURCE_DATE_EPOCH':str(epoch),'PYTHONDONTWRITEBYTECODE':'1','PIP_NO_INDEX':'1'}
    with tempfile.TemporaryDirectory(prefix='isophotonix-release-') as temporary:
        scratch=Path(temporary)
        first=pair(scratch,'first',ROOT,env)
        second=pair(scratch,'second',ROOT,env)
        if first.keys()!=second.keys() or any(digest(path)!=digest(second[name]) for name,path in first.items()):
            raise RuntimeError('Clean independent wheel/sdist builds have different contents.')
        wheel=next(p for p in first.values() if p.suffix=='.whl')
        source=next(p for p in first.values() if p.name.endswith('.tar.gz'))
        wheel_dir=scratch/'from-source'
        wheel_dir.mkdir()
        command(['-m','pip','wheel','--no-index','--no-deps','--no-build-isolation','-w',str(wheel_dir),str(source)],scratch,env)
        if digest(wheel_dir/wheel.name)!=digest(wheel):
            raise RuntimeError('Wheel rebuilt offline from the source distribution differs from the direct wheel.')
        with tarfile.open(source) as a,zipfile.ZipFile(wheel) as b:
            members=a.getmembers()
            if any(not (m.isdir() or m.isreg()) or Path(m.name).is_absolute() or '..' in Path(m.name).parts
                   or m.uid or m.gid or m.mtime!=epoch for m in members):
                raise ValueError('Noncanonical source distribution member or metadata.')
            if len({m.name for m in members})!=len(members) or len(set(b.namelist()))!=len(b.namelist()) or b.testzip():
                raise ValueError('Duplicate or damaged archive members.')
            wheel_members=len(b.namelist())
            source_members=sum(m.isfile() for m in members)
        report={'schema':'isophotonix-local-release-v1','epoch':epoch,'independent_build_pairs':2,
                'offline_source_to_wheel_byte_identical':True,'wheel_members':wheel_members,'source_files':source_members,
                'artifacts':{name:{'bytes':p.stat().st_size,'sha256':digest(p)} for name,p in first.items()}}
        if output is not None:
            output.mkdir(parents=True,exist_ok=True)
            for name,p in first.items():
                dest=output/name
                if dest.is_symlink() or (dest.exists() and (not dest.is_file() or digest(dest)!=digest(p))):
                    raise ValueError('Output already contains different bytes; select a fresh output directory: '+str(dest))
            for name,p in first.items():
                dest=output/name
                if dest.exists():
                    continue
                # A complete same-directory temporary file is linked atomically.
                with tempfile.NamedTemporaryFile(dir=output,prefix='.release-',delete=False) as stream:
                    pending=Path(stream.name)
                    try:
                        with p.open('rb') as src:
                            shutil.copyfileobj(src,stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                        os.link(pending,dest)
                    finally:
                        pending.unlink(missing_ok=True)
        return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Keep the verified pair in this local directory.')
    parser.add_argument('--receipt',type=Path,help='Write the verification JSON to a fresh file.')
    parser.add_argument('--epoch',type=int,default=int(os.environ.get('SOURCE_DATE_EPOCH','315532800')))
    a=parser.parse_args()
    report=verify(a.output,a.epoch)
    payload=json.dumps(report,indent=2)+'\n'
    if a.receipt:
        with a.receipt.open('x') as f:
            f.write(payload)
    print(payload,end='')

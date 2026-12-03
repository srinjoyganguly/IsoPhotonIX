"""Rebuild an exact historical ring CUDA source archive from ordinary tracked Git objects."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

ROOT=Path(__file__).resolve().parents[1]
LOCATOR=ROOT/'docs/verification/ring-source-locator.json'


def rebuild(study):
    locator=json.loads(LOCATOR.read_bytes());record=locator['studies'][study];blob=io.BytesIO();members={}
    paths=record['member_paths']
    if paths!=sorted(set(paths)):raise ValueError('Invalid archive member catalog.')
    rev=record['default_tree']
    if not re.fullmatch(r'[0-9a-f]{40}',rev):raise ValueError('Expected an immutable Git commit.')
    with ZipFile(blob,'w',compression=ZIP_DEFLATED) as z:
        for name in paths:
            path=PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or path.as_posix()!=name or '\\' in name or ':' in name:
                raise ValueError('Unexpected numerical source path.')
            proc=subprocess.run(['git','cat-file','blob',rev+':'+name],cwd=ROOT,capture_output=True)
            if proc.returncode:raise RuntimeError(f'Exact source missing for {name} at {rev}. A full checkout containing the recorded Git history is required.')
            members[name]=hashlib.sha256(proc.stdout).hexdigest()
            info=ZipInfo(name);info.compress_type=ZIP_DEFLATED;z.writestr(info,proc.stdout)
        manifest=dict(files=members,git_head=record['recorded_head'],scope=locator['archive_scope'])
        info=ZipInfo('frozen-manifest.json');info.compress_type=ZIP_DEFLATED
        z.writestr(info,(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode())
    result=blob.getvalue()
    if len(result)!=record['archive_bytes'] or hashlib.sha256(result).hexdigest()!=record['expected_sha256']:
        raise ValueError('Rebuilt archive does not match the original native source bytes.')
    return record,result


def store(study,output=None,verify_only=False):
    record,content=rebuild(study)
    path=output or ROOT/'datasets'/record['directory']/'registered-numerics.zip'
    if path.exists():
        if path.read_bytes()!=content:raise ValueError('Existing archive differs. Original file preserved.')
    elif not verify_only:
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.ring-archive-') as temp:
            temp.write(content);temp.flush();os.fsync(temp.fileno())
            try:os.link(temp.name,path)
            except FileExistsError:
                if path.read_bytes()!=content:raise ValueError('Conflicting concurrent archive publication.')
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=('loaded-ring','circulation'))
    p.add_argument('--output',type=Path,help='Optional destination for the verified archive')
    p.add_argument('--verify-only',action='store_true',help='Reconstruct and check all bytes without creating a file')
    a=p.parse_args();r=store(a.study,a.output,a.verify_only)
    print(r['expected_sha256'],r['archive_bytes'],'bytes')

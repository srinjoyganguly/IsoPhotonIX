"""Check indexed source, protected legacy evidence and the locally built wheel."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

MIB = 1024**2
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'docs/datasets/manifest.json'
TRANSIENT = {'.local', '.venv', '__pycache__', 'node_modules', 'runs', '.env', '.isophotonix-scratch-v1'}
RAW_EXTENSIONS = {'.npz', '.zip', '.whl', '.mp4', '.h5', '.hdf5', '.blend'}


def git(*args, input=None):
    return subprocess.check_output(['git', *args], cwd=ROOT, input=input)


def check(wheel=None):
    exceptions = {e['path']: e for e in json.loads(MANIFEST.read_text())['entries']}
    entries = []
    for row in filter(None, git('ls-files', '--stage', '-z').split(b'\0')):
        state, path = row.decode().split('\t', 1)
        mode, oid, stage = state.split()
        if stage != '0' or mode not in {'100644', '100755'}:
            raise ValueError(f'Review nonregular or unmerged tracked entry: {path}')
        entries.append((path, oid))
    sizes = git('cat-file', '--batch-check=%(objectsize)', input=''.join(oid+'\n' for _, oid in entries).encode()).splitlines()
    problems = []
    missing = exceptions.keys() - {name for name, _ in entries}
    problems.extend(f'protected file removed without verified relocation: {name}' for name in sorted(missing))
    source = protected = 0
    for (name, oid), rawsize in zip(entries, sizes, strict=True):
        size = int(rawsize)
        path = Path(name)
        if TRANSIENT.intersection(path.parts):
            problems.append(f'private or generated path: {name}')
        if name in exceptions:
            e = exceptions[name]
            if e['git_blob'] != oid or e['bytes'] != size:
                problems.append(f'changed protected data; verify scientific receipt and digest: {name}')
            protected += size
        else:
            source += size
            if size > MIB or path.suffix.lower() in RAW_EXTENSIONS:
                problems.append(f'unreviewed large or raw file: {name}')
    if source >= 25*MIB:
        problems.append('reviewable source exceeds 25 MiB')
    if wheel:
        if wheel.stat().st_size >= 10*MIB:
            problems.append('core wheel exceeds 10 MiB')
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                path = Path(name)
                if TRANSIENT.intersection(path.parts) or path.suffix.lower() in RAW_EXTENSIONS or '..' in path.parts or path.is_absolute():
                    problems.append(f'unexpected wheel member: {name}')
    print(f'Reviewable source {source:,} bytes; protected historical artifacts {protected:,} bytes; total {source+protected:,} bytes.')
    if problems:
        raise SystemExit('\n'.join(problems))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', type=Path)
    parser.add_argument('--verify-archives', action='store_true', help='rehash the working copies of listed evidence')
    args = parser.parse_args()
    if args.verify_archives:
        for entry in json.loads(MANIFEST.read_text())['entries']:
            path = ROOT / entry['path']
            if not path.is_file() or path.is_symlink():
                raise SystemExit(f'Missing or irregular protected artifact: {path}')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
                    raise SystemExit(f'Digest mismatch: {path}')
    check(args.wheel)

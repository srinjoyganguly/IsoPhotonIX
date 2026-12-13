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


def published_tree(manifest):
    """Check the published identity/length of every catalog entry in one immutable Git tree."""
    from urllib.request import Request,urlopen
    groups = {}
    for row in manifest['entries'] + manifest.get('external_entries', []):
        revision = row.get('revision', manifest['baseline_commit'])
        if not isinstance(revision, str) or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('Expected an immutable dataset revision.')
        groups.setdefault(revision, []).append(row)
    urls = []
    for revision, rows in groups.items():
        url = 'https://api.github.com/repos/srinjoyganguly/IsoPhotonIX/git/trees/' + revision + '?recursive=1'
        req = Request(url, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'IsoPhotonIX-reference-audit'})
        # The repository and revision are fixed above. Keep the optional CI token on this
        # request only; a redirect never inherits an unredirected authorization header.
        import os
        token = os.environ.get('ISOPHOTONIX_TREE_READ_TOKEN')
        if token:
            req.add_unredirected_header('Authorization', 'Bearer ' + token)
        with urlopen(req, timeout=45) as response:
            tree = json.load(response)
        if tree.get('truncated') or tree['sha'] != revision:
            raise ValueError('The published catalog tree was incomplete or had another identity.')
        objects = {r['path']: r for r in tree['tree'] if r['type'] == 'blob'}
        for row in rows:
            item = objects.get(row['path'], {})
            if (item.get('sha'), item.get('size')) != (row['git_blob'], row['bytes']):
                raise ValueError('Published Git identity differs for ' + row['path'])
        urls.append(url)
    return ', '.join(urls)


def check(wheel=None):
    manifest = json.loads(MANIFEST.read_text())
    exceptions = {e['path']: e for e in manifest['entries']}
    relocated = {e['path']: e for e in manifest.get('external_entries', [])}
    if exceptions.keys() & relocated.keys():
        raise ValueError('A file is present in both local and external inventories.')
    entries = []
    for row in filter(None, git('ls-files', '--stage', '-z').split(b'\0')):
        state, path = row.decode().split('\t', 1)
        mode, oid, stage = state.split()
        if stage != '0' or mode not in {'100644', '100755'}:
            raise ValueError(f'Review nonregular or unmerged tracked entry: {path}')
        entries.append((path, oid))
    sizes = git('cat-file', '--batch-check=%(objectsize)', input=''.join(oid+'\n' for _, oid in entries).encode()).splitlines()
    problems = []
    tracked = {name for name, _ in entries}
    problems.extend(f'verified external file is still tracked: {name}' for name in sorted(relocated.keys() & tracked))
    # Optional archived evidence may be absent from a clone. All protocols and results
    # promised by the offline benchmark catalog must already be in its Git index.
    benchmarks = json.loads(git('show', ':docs/benchmarks.json'))['entries']
    official = {'docs/' + row[key] for row in benchmarks for key in ('result', 'protocol')}
    problems.extend(f'registered offline benchmark is untracked: {path}' for path in sorted(official-tracked))
    # A restored or ignored original can mask a broken export on the developer machine.
    # Read both lists from the same index as the file identities being checked.
    required = set(git('show', ':packaging/source-files.txt').decode().splitlines())
    routes = json.loads(git('show', ':docs/verification/finite-fiber-research-routes.json'))['routes']
    required.update('docs/verification/' + row[key] for row in routes
                    for key in ('proof', 'memory_profile') if row.get(key))
    problems.extend(f'required distribution input is untracked: {path}' for path in sorted(required-tracked))
    missing = exceptions.keys() - tracked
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
    parser.add_argument('--verify-remote-tree',action='store_true',help='compare all catalog identities against the pinned published Git tree without downloading the arrays')
    parser.add_argument('--verify-external', action='store_true', help='retrieve relocated files and verify their registered digests')
    parser.add_argument('--verify-archives', action='store_true', help='rehash the working copies of listed evidence')
    args = parser.parse_args()
    if args.verify_remote_tree:
        print('Published Git tree verified:',published_tree(json.loads(MANIFEST.read_bytes())))
    if args.verify_archives:
        for entry in json.loads(MANIFEST.read_text())['entries']:
            path = ROOT / entry['path']
            if not path.is_file() or path.is_symlink():
                raise SystemExit(f'Missing or irregular protected artifact: {path}')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
                    raise SystemExit(f'Digest mismatch: {path}')
    if args.verify_external:
        import sys
        import tempfile
        sys.path.insert(0, str(ROOT))
        from backend.dataset_catalog import fetch
        entries = json.loads(MANIFEST.read_text()).get('external_entries', [])
        with tempfile.TemporaryDirectory(prefix='isophotonix-catalog-audit-') as directory:
            for i, entry in enumerate(entries):
                fetch(ROOT, entry['path'], Path(directory) / str(i))
        print(f'Verified {len(entries)} immutable external files.')
    check(args.wheel)

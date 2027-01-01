"""Retrieve one immutable, digest-verified reference file on explicit request."""
from contextlib import contextmanager
import hashlib
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import zlib
from urllib.request import urlopen
from uuid import uuid4

from .archive_io import open_artifact


def catalog(root):
    manifest = json.loads((Path(root) / 'docs/datasets/manifest.json').read_bytes())
    revision = manifest['baseline_commit']
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Dataset catalog must identify an immutable revision.')
    rows = {}
    for item in [*manifest['entries'], *manifest.get('external_entries', [])]:
        name = item['path']
        if (not re.fullmatch(r'(?:docs/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+|frontend/evidence/[A-Za-z0-9_-]+\.png)', name)
                or '..' in Path(name).parts or name in rows or not re.fullmatch('[0-9a-f]{64}', item['sha256'])
                or type(item['bytes']) is not int or item['bytes'] <= 0):
            raise ValueError('Invalid identity, size or checksum in the dataset catalog.')
        source_revision = item.get('revision', revision)
        if not isinstance(source_revision, str) or not re.fullmatch('[0-9a-f]{40}', source_revision):
            raise ValueError('Dataset entry must identify an immutable Git revision.')
        rows[name] = {**item, 'revision': source_revision,
                      'url': f'https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/{source_revision}/{name}'}
    return rows


@contextmanager
def _directory(path):
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    path = Path(path).absolute()
    if '..' in path.parts:
        raise ValueError('Choose a canonical output directory.')
    directory = os.open('/', flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory
    finally:
        os.close(directory)


def _verify(source, row, sink=None):
    size, digest = 0, hashlib.sha256()
    while block := source.read(min(1024 * 1024, row['bytes'] - size + 1)):
        size += len(block)
        if size > row['bytes']:
            raise ValueError('Reference exceeds the registered size.')
        digest.update(block)
        if sink is not None:
            sink.write(block)
    if size != row['bytes'] or digest.hexdigest() != row['sha256']:
        raise ValueError('Reference size or SHA-256 differs from the catalog.')


def _existing(directory, name, row):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != row['bytes']:
            raise ValueError('An existing output differs from the registered reference.')
        _verify(stream, row)
    return True


def _packed_copy(root, row):
    if root is None or row.get('lossless_offline_copy') != row['path'] + '.gz':
        return None
    path = Path(root) / row['lossless_offline_copy']
    if path.parent.resolve() != path.absolute().parent:
        raise ValueError('Indirect packed reference directory.')
    return path if os.path.lexists(path) else None


@contextmanager
def _source(row,local_source,git_root,packed=None):
    if local_source is not None:
        with open_artifact(local_source) as source:yield source
    elif packed is not None:
        with open_artifact(packed) as sealed:
            info = os.fstat(sealed.fileno())
            if git_root is not None and packed.absolute() == Path(git_root).absolute()/row['lossless_offline_copy']:
                if info.st_uid != os.getuid() or info.st_nlink != 1:
                    raise ValueError('Use a user-owned checkout archive with a single link.')
            if info.st_size > row['bytes'] + 65536:
                raise ValueError('Packed archive exceeds the compressed-size allowance.')
            try:
                with gzip.GzipFile(fileobj=sealed) as source:
                    yield source
            except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
                raise ValueError('Invalid packed reference archive.') from exc
    elif git_root is not None:
        revision=row['revision']+':'+row['path']
        env={**os.environ,'GIT_NO_LAZY_FETCH':'1','GIT_TERMINAL_PROMPT':'0','GIT_ALLOW_PROTOCOL':'file'}
        try:
            blob=subprocess.check_output(['git','rev-parse','--verify',revision],cwd=git_root,env=env,stderr=subprocess.DEVNULL,text=True).strip()
        except (FileNotFoundError,subprocess.CalledProcessError) as e:
            raise ValueError('Pinned Git history is unavailable locally. Use --download, or transfer the catalog file with datasets fetch --from-file.') from e
        if blob!=row['git_blob']:raise ValueError('Pinned Git object identity differs from the catalog.')
        with subprocess.Popen(['git','cat-file','blob',blob],cwd=git_root,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            with proc.stdout as source:yield source
            if proc.wait()!=0:raise ValueError('Reading the local pinned Git blob failed.')
    else:
        with urlopen(row['url'],timeout=45) as source:yield source


def fetch(root, identifier, output, *, local_source=None,git_root=None):
    """Publish a complete, verified reference. Preserve a different existing output."""
    row = catalog(root).get(identifier)
    if row is None:
        raise ValueError('Unknown dataset ID. Use isophotonix datasets list to see available files.')
    output = Path(output).expanduser().absolute()
    if output.name in ('', '.', '..'):
        raise ValueError('Select an output filename inside an existing directory.')
    with _directory(output.parent) as directory:
        if _existing(directory, output.name, row):
            return output
        name = '.isophotonix-reference-' + uuid4().hex
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        owned = os.fstat(fd)
        try:
            with os.fdopen(fd, 'wb') as sink:
                packed = None
                if git_root is not None and local_source is None:
                    # An installed CLI can restore an offline checkout whose
                    # packed measurements are absent from the smaller wheel.
                    packed = _packed_copy(root, row) or _packed_copy(git_root, row)
                with _source(row,local_source,git_root,packed) as stream:
                    _verify(stream, row, sink)
                sink.flush()
                os.fsync(sink.fileno())
            if not os.path.samestat(owned, os.stat(name, dir_fd=directory, follow_symlinks=False)):
                raise ValueError('The reference staging file changed.')
            try:
                os.link(name, output.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
            except FileExistsError:
                if not _existing(directory, output.name, row):
                    raise ValueError('Output changed during publication.')
            os.fsync(directory)
        finally:
            try:
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                current = None
            if current is not None and os.path.samestat(owned, current):
                os.unlink(name, dir_fd=directory)
    return output

def calibration_rows(root):
    return [row for row in catalog(root).values() if row['path'].startswith('docs/verification/') and row['path'].endswith('.npz')]


def cache_path(checkout,row):
    suffix = Path(row['path']).suffix
    directory = {'.npz': 'calibration-arrays', '.png': 'archived-figures', '.svg': 'archived-figures'}.get(suffix, 'archived-receipts')
    return Path(checkout) / 'datasets' / directory / (row['sha256'] + suffix)


def restore_arrays(root,checkout,*,identifier=None,all_arrays=False,regression=False,grating_meshes=False,download=False):
    """Restore the original paths used by historical analyses. Network is explicit."""
    checkout=Path(checkout).expanduser().absolute()
    if checkout.resolve()!=checkout or not (checkout/'docs/verification').is_dir():
        raise ValueError('Choose the root of an existing IsoPhotonIX source checkout.')
    if sum(map(bool,(identifier,all_arrays,regression,grating_meshes)))!=1:raise ValueError('Choose one catalog ID, --regression, --grating-meshes or --all.')
    if identifier:
        row = catalog(root).get(identifier)
        if row is None:
            raise ValueError('Unknown reference ID. Run isophotonix datasets list to see available files.')
        selected = [row]
    else:
        rows = calibration_rows(root)
        flag = 'grating_mesh_fixture' if grating_meshes else 'regression_fixture'
        selected = rows if all_arrays else [row for row in rows if row.get(flag)]
        if not selected:
            raise ValueError('The catalog has no matching calibration arrays.')
    for row in selected:
        cached=cache_path(checkout,row)
        local=cached if os.path.lexists(cached) else None
        yield fetch(root,row['path'],checkout/row['path'],local_source=local,
                    git_root=None if local or download else checkout)


def analysis_archive(path):
    """Resolve an optional historical archive without network, preserving arbitrary user input paths."""
    path=Path(path)
    if path.is_file():return path
    root=Path(__file__).resolve().parents[1]
    parent=root/'docs/verification'
    if path.absolute().parent==parent:
        identifier='docs/verification/'+path.name
        row=next((r for r in calibration_rows(root) if r['path']==identifier),None)
        if row is not None:
            cached=cache_path(root,row)
            if cached.is_file():
                with open_artifact(cached) as stream:_verify(stream,row)
                return cached
            raise FileNotFoundError('Optional calibration array '+identifier+' ('+row['sha256']+'). Restore with: isophotonix datasets restore --id '+identifier+' --checkout .; add --download for a shallow checkout.')
    return path


def calibration_inventory(root,state=None):
    return [{'id':row['path'],'bytes':row['bytes'],'sha256':row['sha256'],'revision':row['revision'],
             'url':row['url'],'checkout_file_present':(Path(root)/row['path']).is_file(),
             'cache_file_present':any(cache_path(base,row).is_file() and not cache_path(base,row).is_symlink() for base in (root,state or root))} for row in calibration_rows(root)]


def historical_report_bytes(path):
    """Read a published analysis input from checkout, verified cache, or local history.

    Missing uncatalogued reports remain optional for legacy index builders. An archived
    report cannot silently disappear from a regenerated index. This never uses network.
    """
    path = Path(path).absolute()
    root = Path(__file__).resolve().parents[1]
    if path.parent != root / 'docs/verification':
        return path.read_bytes() if path.is_file() else None
    row = catalog(root).get(path.relative_to(root).as_posix())
    if row is None:
        return path.read_bytes() if path.is_file() else None
    cached = cache_path(root, row)
    local = path if os.path.lexists(path) else cached if os.path.lexists(cached) else None
    packed = _packed_copy(root, row) if local is None else None
    if local is None and packed is None and not (root / '.git').exists():
        raise FileNotFoundError('Archived reference ' + row['path'] + ' is needed to regenerate this index. Restore it with isophotonix datasets restore --id ' + row['path'] + ' --checkout . --download or import its verified copy.')
    with _source(row, local, None if local else root, packed) as stream:
        data = BytesIO()
        _verify(stream, row, data)
        return data.getvalue()


def required_report_bytes(path):
    """Resolve a mandatory analysis input, including offline copies of published reports."""
    data = historical_report_bytes(path)
    if data is None:
        raise FileNotFoundError(path)
    return data

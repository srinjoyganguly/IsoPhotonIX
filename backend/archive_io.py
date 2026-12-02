"""Stream regular local artifacts into ZIPs, hashing the bytes actually written."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import stat
import zipfile


@contextmanager
def open_artifact(path):
    path = Path(path).absolute()
    if '..' in path.parts:
        raise ValueError('Archive input must have a canonical path.')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open('/', flags)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Only regular run artifacts can be exported.')
            yield stream
    finally:
        os.close(directory)


def copy_artifact(archive, name, path, *, expected=None):
    target = Path(name)
    if target.is_absolute() or target.as_posix() != name or '..' in target.parts or '\\' in name or ':' in name:
        raise ValueError('Invalid portable archive member name.')
    digest = hashlib.sha256()
    size = 0
    member = zipfile.ZipInfo(name)
    member.compress_type = zipfile.ZIP_DEFLATED
    member.external_attr = 0o100644 << 16
    with open_artifact(path) as source, archive.open(member, 'w', force_zip64=True) as destination:
        while chunk := source.read(1024 * 1024):
            destination.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    record = {'sha256': digest.hexdigest(), 'size_bytes': size}
    if expected is not None and expected != record:
        raise ValueError(f'Result artifact changed during export: {name}')
    return record


def native_result_names(config):
    names = {'arrays.npz'}
    if config.get('study_type') == 'waveguide-ports-2d':
        names.update(('spectra.npz', 'spectrum.csv', 'reference-monitors.npz', 'device-monitors.npz'))
    if config.get('study_type') in ('waveguide-ports-3d', 'taper-ports-3d'):
        from .sparameters import STAGES
        names.update(('sparameters.npz', 'sparameters.csv', 'port-modes.npz'))
        names.update(stage.replace('_', '-')+'-monitors.npz' for stage in STAGES)
    return names

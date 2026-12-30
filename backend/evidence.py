"""Bounded local installation of the pinned historical spatial reference gallery."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import zlib

SPATIAL_INDEX = 'v012-calibrated-index.json'
SIZE = 18336848
SHA256 = 'b4be6e0bc88bf82d2b3efccc78028f237b3d80af5056c0ca8ee37314112f0289'
URL = ('https://raw.githubusercontent.com/srinjoyganguly/IsoPhotonIX/'
       '8ecd616d66708f1648ddde8626545b02729bbd2e/docs/verification/' + SPATIAL_INDEX)


def recorded_json(path, size, digest):
    """Read an entire archived local JSON measurement, preserving every digit."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as raw:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= size + 1024:
                raise ValueError("Unexpected packed measurement size.")
            with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
                data = stream.read(size+1)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError("Cannot read the recorded measurement.") from exc
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("The original measurement checksum does not match.")
    return json.loads(data)


def verified_bytes(path):
    # O_NONBLOCK also ensures a replaced FIFO cannot stall a service worker.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != SIZE:
            raise ValueError('Expected the original 18,336,848-byte spatial reference file.')
        data = source.read(SIZE+1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('The spatial reference digest differs from the registered dataset.')
    return data


def import_reference(source, state):
    data = verified_bytes(source)
    state = Path(state).expanduser().absolute()
    location = state/'datasets'
    if location.resolve(strict=False) != location:
        raise ValueError('The dataset directory must be a canonical local path.')
    location.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = location/SPATIAL_INDEX
    if os.path.lexists(destination):
        verified_bytes(destination)
        return destination
    with tempfile.NamedTemporaryFile(dir=location, prefix='.spatial-') as temporary:
        temporary.write(data)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, destination)
        except FileExistsError:
            verified_bytes(destination)
    return destination


def gallery_index(packaged, state, *, physical_axes=False):
    installed = state/'datasets'/SPATIAL_INDEX
    if os.path.lexists(installed):
        if installed.parent.resolve() != installed.parent:
            raise ValueError('The registered dataset path changed.')
        data=json.loads(verified_bytes(installed))
    else:
        data=json.loads(packaged.read_bytes())
    if physical_axes:
        # Historical signed gallery previews precede the E_z-coordinate label.
        for entry in data.get('grating-3d',{}).get('recorded',[]):
            report=entry.get('report',{})
            field=entry.get('field')
            if (report.get('case_id')=='finite-grating-3d' and field and 'coordinate_basis' not in field and
                (field['horizontal_axis'],field['vertical_axis'],field['component'])==('x','z','Ey')):
                dx=1/report['settings']['resolution']
                field['horizontal_um']=[x-.5*dx for x in field['horizontal_um']]
                field['coordinate_basis']='fdtdx-ez-colocated'
    return data


def compact_index(content, limit=40):
    """Sample genuine preview pixels on both physical axes, preserving spectra."""
    groups = json.loads(content)
    for group in groups.values():
        for record in group.get('recorded', []):
            field = record.get('field')
            if not field or 'display_sampling' in field:
                continue
            x, y, values = field['horizontal_um'], field['vertical_um'], field['values']
            if len(values) != len(y) or any(len(row) != len(x) for row in values):
                raise ValueError('Recorded field dimensions differ from its physical axes.')
            def indices(length):
                if length <= limit:
                    return range(length)
                return [round(i*(length-1)/(limit-1)) for i in range(limit)]
            ix, iy = indices(len(x)), indices(len(y))
            field['horizontal_um'] = [x[i] for i in ix]
            field['vertical_um'] = [y[i] for i in iy]
            field['values'] = [[values[j][i] for i in ix] for j in iy]
            field['display_sampling'] = {'reference_pixels_xy': [len(x), len(y)], 'sampled_pixels_xy':[len(ix), len(iy)]}
            field['description'] += ' Core preview uses sampled measured values. Install the optional spatial reference gallery for its full recorded sampling.'
    return json.dumps(groups, separators=(',', ':'), allow_nan=False).encode()

"""Keep verified portable calibration arrays in the local digest cache and commit their rebuild locator."""
import argparse
import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile
from pathlib import Path
import numpy as np
if __package__:
    from .check_benchmark_manifest import calibration_bytes
else:
    from check_benchmark_manifest import calibration_bytes

ROOT=Path(__file__).resolve().parents[1]
STUDIES={
    'bend':('differential-bend','differential-bend-12sigma','differential-bend-spectra.npz',
        'scripts/qualify_differential_bend.py summarize --data {raw} --output {receipt} --spectra {bundle}',
        'scripts/run_differential_bend_campaign.py --data {raw} --worker /path/to/fdtdx-gpu/bin/python','acquisitions'),
    'grating':('grating-xz-sampling','grating-xz-sampling','grating-xz-spectra.npz',
        'scripts/run_grating_xz_sampling.py --analyze-only --data {raw} --worker /path/to/fdtdx-gpu/bin/python --output {receipt} --spectra {bundle}',
        'scripts/run_grating_xz_sampling.py --data {raw} --worker /path/to/fdtdx-gpu/bin/python --output {receipt} --spectra {bundle}','native_acquisitions'),
    'loaded-ring':('loaded-ring-x-registration','loaded-ring-x-registration','loaded-ring-x-spectra.npz',
        'scripts/qualify_loaded_ring_x_registration.py --data {raw} --public datasets/loaded-ring-x-registration-preflight --output {receipt} --spectra {bundle}',
        'scripts/run_loaded_ring_x_registration.py --data {raw} --public datasets/loaded-ring-x-registration-preflight --worker /path/to/fdtdx-gpu/bin/python --output {receipt} --spectra {bundle} --memory-plan {raw}/fresh-memory.json --extension-cutoff-utc EXPLICIT_UTC_END','native_acquisitions'),
}


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def store(study,source=None):
    label,dirname,filename,reduce,acquire,ids=STUDIES[study]
    receipt=ROOT/'docs/verification'/(label+'.json');raw=ROOT/'datasets'/dirname
    old=calibration_bytes(receipt)
    meta=json.loads(old);portable=meta['portable_spectra'];expected=portable['sha256']
    if not isinstance(expected,str) or not re.fullmatch(r'[0-9a-f]{64}',expected):
        raise ValueError('Receipt contains an invalid SHA-256 digest.')
    cache=ROOT/'datasets/calibration-arrays';cache.mkdir(parents=True,exist_ok=True)
    if cache.is_symlink() or cache.resolve()!=cache:raise ValueError('Invalid cache root.')
    target=cache/(expected+'.npz')
    if source is None:
        source=next((p for p in (raw/filename,receipt.parent/filename,target) if p.is_file()),None)
    if source is None:raise FileNotFoundError('No verified local archive. Rebuild it from the registered acquisition.')
    source=Path(source).absolute()
    permitted=(raw/filename,receipt.parent/filename,target)
    if source not in permitted or source.is_symlink() or source.resolve()!=source:raise ValueError('Unexpected native bundle path.')
    if digest(source)!=expected or source.stat().st_size!=portable['bytes']:raise ValueError('Source digest or size mismatch.')
    if not target.exists():
        os.link(source,target)
    if target.is_symlink() or digest(target)!=expected:raise ValueError('Cached artifact failed verification.')
    with np.load(target,allow_pickle=False) as a:
        arrays={name:{'shape':list(a[name].shape),'dtype':a[name].dtype.str} for name in a.files}
    args=dict(raw=str(raw.relative_to(ROOT)),receipt=str(receipt.relative_to(ROOT)),bundle=str((raw/filename).relative_to(ROOT)))
    portable.update(cache_path=str(target.relative_to(ROOT)),array_layout=arrays,native_acquisition_records=ids,
        native_data_directory=args['raw'],source='Computed locally from the hashed native FDTDX/CUDA stage records in this receipt. The result is retained in the local digest cache. Fresh checkouts can run the recorded acquisition and reduction.',
        rebuild_from_native_inputs=reduce.format(**args),native_reacquisition=acquire.format(**args),
        verify_and_cache=f'scripts/store_verification_spectra.py {study} --archive {args["bundle"]}')
    if not old.endswith(b'\n'):raise ValueError('Unexpected JSON record.')
    updated=(json.dumps(meta,allow_nan=False,separators=(',',':'))+'\n').encode()
    if updated!=old:
        if not receipt.is_file():
            raise ValueError('Regenerate a plain receipt before updating its spectrum locator.')
        with NamedTemporaryFile(dir=receipt.parent,prefix=receipt.name+'.',delete=False) as tmp:
            staged=Path(tmp.name)
            try:
                tmp.write(updated);tmp.flush();os.fsync(tmp.fileno())
                os.chmod(staged,receipt.stat().st_mode & 0o777)
                staged.replace(receipt)
            finally:
                staged.unlink(missing_ok=True)
    for p in permitted[:2]:
        if p.exists():
            if p.is_symlink() or p.resolve()!=p or digest(p)!=expected:raise ValueError('Preserving unexpected secondary file.')
            p.unlink()
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study',choices=STUDIES)
    parser.add_argument('--archive',type=Path);args=parser.parse_args();print(store(args.study,args.archive))

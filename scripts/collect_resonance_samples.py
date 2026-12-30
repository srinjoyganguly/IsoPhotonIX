"""Extract only IsoPhotonIX native ring powers and provenance for the offline inspector."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import historical_report_bytes
from backend.resonance import normalize_spectrum

VERIFY = Path('docs/verification')
SAVED = Path('datasets/loaded-ring-poles')
CASES = (
    ('ansys-r20', 'lumerical', 'v014-ring3d-lumerical-r20-t3200-reciprocal-wall.json', 'Ansys ring geometry · 20 cells/µm · 8σ pulse'),
    ('ansys-r24', 'lumerical', 'v014-ring3d-lumerical-r24-t3200-reciprocal-wall.json', 'Ansys ring geometry · 24 cells/µm · 8σ pulse'),
    ('tidy-r20', 'tidy3d', 'v014-ring3d-tidy3d-r20-t4800-wall-tensor.json', 'Tidy3D ring geometry · 20 cells/µm · native wall tensor'),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_catalog():
    catalog = {}
    for key, geometry, name, label in CASES:
        path = VERIFY/name
        raw = historical_report_bytes(path)
        record = json.loads(raw)
        row = record['series'][geometry]
        catalog[key] = {'source': {'label': label, 'solver': 'IsoPhotonIX FDTDX on NVIDIA CUDA',
                                   'receipt': name, 'receipt_sha256': sha256(raw).hexdigest(), 'raw_sha256': record['arrays_sha256'],
                                   'qualification': 'Original per-bin port power mask from this native run.'},
                        'wavelength_um': row['wavelength_um'], 'valid_bin': row['valid_bins'],
                        'channels': {channel: row[channel] for channel in ('drop','through','reflection')}}
    case = SAVED/'r20-zero-t1-case.json'
    meta = json.loads(case.read_bytes())
    identity = meta['raw_spectra']
    archive = SAVED/'r20-zero-t1-spectra.npz'
    if identity['name'] != archive.name or identity['bytes'] != archive.stat().st_size or identity['sha256'] != digest(archive):
        raise ValueError('Corrected native spectrum does not match its registered receipt.')
    with np.load(archive, allow_pickle=False) as raw:
        window = list(raw['window_fraction']).index(1.0)
        waves = raw['wavelength_um'].tolist()
        power = (np.abs(raw['drop'][window])**2).tolist()
    catalog['ansys-r20-dense'] = {'source': {'label': 'Ansys ring geometry · 20 cells/µm · 12σ pulse · dense DFT',
                                              'solver': 'IsoPhotonIX FDTDX on NVIDIA CUDA', 'receipt': case.name,
                                              'receipt_sha256': digest(case), 'raw_sha256': identity['sha256'],
                                              'fourier_resolution': f"Approximate finite-record Fourier spacing {meta['approx_fourier_wavelength_nm']:.4f} nm at the sampled line.",
                                              'qualification': 'Every DFT frequency uses the same finite time trace. Source power was qualified at the nearest registered 0.1 nm peak bin; per-bin masks across the dense grid are unavailable. Independent time-domain pole agreement remains open.'},
                                   'wavelength_um': waves, 'channels': {'drop': power}}
    for case in catalog.values():
        for name, power in case['channels'].items():
            normalize_spectrum({'schema': 'isophotonix-power-spectrum', 'schema_version': 1,
                                **{k:v for k,v in case.items() if k != 'channels'}, 'power': power})
    return catalog


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    body=(json.dumps(make_catalog(), ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode()
    args.output.write_bytes(gzip.compress(body,mtime=0) if args.output.suffix=='.gz' else body)

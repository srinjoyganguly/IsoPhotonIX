"""Verify that each named benchmark resolves to its registered local protocol and result."""
import argparse
import gzip
import zlib
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


# These original JSON identities travel in the installed source archive as well.
PACKED = {
    "verification/differential-bend.json.gz": "e4653591501b11e6c6eec93a9d92b9dea34fe0fa8b57ba28403fb467eb93ffe9",
    "verification/loaded-ring-direction.json.gz": "c94fc00454415e25cd0e86e76c706aff655ec95fddf48e6d39d8e1933afeb100",
    "verification/ring-upper-response.json.gz": "8bb8dcd2451ef190bbb9bf30e028eb0870fdd2111911ce92a67f301090abce51",
    "verification/resonance-inspector-native.json.gz": "5dedf911cfe2a6b0b2fd45f45099b59c22d74a369dc2ef8c1c6beb88d8359891",
    "verification/design-tolerance-results.json.gz": "ab9616867ed84be935859423a4117d9f3e53ead37844dddd606dde11d7d0201e",
    "verification/fdfd-periodic-refinement.json.gz": "f79c11c9b913cd271eb3cfd2f81fb8c12564cfb32ba741e4b6875c9c919828a0",
    "verification/fdtdx-lorentz-native-source-cpu.json.gz": "effe6d8dd40f4309d2538e6eef53bf5b11f4913dd7fd78e6731d5f9b2e1f89ee",
    "verification/fdfd-periodic-independent.json.gz": "9fb344e81935bf75782558e3447cf8eda203f5b962e4f6c3e00b51690173eada",
    "verification/fdtdx-lorentz-fixed-current-cpu.json.gz": "8d33d70a342a921e799501b31a1d82940e42a8303db612ca2298eb9f6b3452b7",
    "verification/material-film-interfaces.json.gz": "b05622a9697315bf57d821a6e29762912963cbe00e3e2a274e629ef994af8e5f",
    "verification/grating-xz-sampling.json.gz": "ef35f68b3586d0bad8384c7e5352445c3b3dcbb383fd4ca44f97ead8e0114ff2",
    "verification/planar-eme.json.gz": "65e8b31b6e4bc6f0ada3f5dd48e8608bca9cc429ebf353991e66711ac0f41a64",
    "verification/dbr-loss.json.gz": "f1d855293bc8476eee2ec898a56adf9a0dabed2cff958ca8df016e1e909d50ce",
    "verification/fabricated-circuit.json.gz": "e0d1dae9a9d2a58150a61bcdb5d4c79b4dab14b058c95e235326392527117308",
    "verification/scalar-wave-cpu.json.gz": "3496e602874f388501e29a78c0df26ed3ca0d3d85e69069904518c1c7d7e4d81",
    "verification/material-fit-refinement.json.gz": "eea3f7661ab5c60f2b3296dc8acf69d9a865e2c5919d926a992bc21f18a028d0",
    "verification/uniaxial-lumerical.json.gz": "2f11ac90faa4658e4ae2432f705a47ee8e3db5a69e979011c8bda2d679e041b8",
    "verification/beamz-planar.json.gz": "5bee5a4429ba05d2a325a3f63956fa43d739f38be1927c4bc98993b326ceb4a8",
    "verification/pupil-astigmatism-cpu.json.gz": "fbec832f098ec49c8f4ca2c2f6c277463326e64614ab0825d39acb687dabf87d",
    "verification/electrostatic-cross-section.json.gz": "79788fccc8036100dc84540e03570a3d0559fcfb6aeb3b49d85ad0a48726a067",
    "verification/ring-loaded-return-paths.json.gz": "3a0697cf2149460ed096ff6c18ec10c27cc70cde017612511c13e2afc8930771"
}
MAX_BYTES = 1024**2


def approved(relative):
    return isinstance(relative,str) and (relative in PACKED or
        re.fullmatch(r'verification/[A-Za-z0-9._-]+[.]json',relative))


def payload_bytes(path, relative):
    if not approved(relative) or path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_BYTES:
        raise ValueError(f'Invalid benchmark evidence path or length {relative!r}.')
    if relative not in PACKED:
        return path.read_bytes()
    try:
        with gzip.open(path, 'rb') as stream:
            raw = stream.read(MAX_BYTES+1)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f'Unreadable compressed evidence {relative!r}.') from exc
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=PACKED[relative]:
        raise ValueError(f'Changed or oversized compressed evidence {relative!r}.')
    return raw


def packed_result(name):
    """Read one pinned result for an independent replay from this checkout."""
    relative = f'verification/{name}.json.gz'
    if relative not in PACKED:
        raise ValueError('Unregistered compressed result.')
    return json.loads(payload_bytes(ROOT/'docs'/relative, relative))


def calibration_bytes(path):
    """Preserve the original JSON identity for calibration and plot replays.

    Recognise only the registered path in this checkout. Independent user
    receipts and regenerated plain inputs keep their own bytes and hashes.
    """
    path = Path(path)
    relative = 'verification/grating-xz-sampling.json.gz'
    packed = ROOT / 'docs' / relative
    if path.absolute() == packed:
        return payload_bytes(path, relative)
    if path.absolute() == packed.with_suffix('') and not path.exists():
        if path.is_symlink():
            raise ValueError('Indirect coupon receipt.')
        return payload_bytes(packed, relative)
    return path.read_bytes()


def document(root, relative):
    if not approved(relative):
        raise ValueError(f'Invalid benchmark evidence path {relative!r}.')
    path = root/relative
    if not path.is_file() or path.is_symlink() or path.resolve().parent != (root/'verification').resolve():
        raise ValueError(f'Absent or indirect benchmark evidence {relative!r}.')
    payload = payload_bytes(path,relative)
    data = json.loads(payload)
    if not isinstance(data, dict) or not data:
        raise ValueError(f'Expected a populated JSON object in {relative!r}.')
    return data, hashlib.sha256(payload).hexdigest()


def verify(index):
    catalog = json.loads(index.read_bytes())
    if set(catalog) != {'schema', 'entries'} or catalog['schema'] != 'isophotonix-benchmark-index-v1':
        raise ValueError('Unknown benchmark catalog schema.')
    ids, pairs = set(), set()
    verified = 0
    if not isinstance(catalog['entries'], list) or not catalog['entries']:
        raise ValueError('At least one measured benchmark is required.')
    for row in catalog['entries']:
        if not isinstance(row, dict) or set(row) != {'id','observable','targets','protocol','result','scope'}:
            raise ValueError('Every entry needs an ID, observable, physical targets, scope, protocol and result.')
        key, targets = row['id'], row['targets']
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9-]{1,64}', key) or key in ids:
            raise ValueError(f'Invalid or duplicate benchmark ID {key!r}.')
        ids.add(key)
        if (not isinstance(targets, list) or not targets or any(not isinstance(i,str) or not i.strip() for i in targets)
                or len(set(targets)) != len(targets)
                or any(not isinstance(row[k],str) or not row[k].strip() for k in ('scope','observable'))):
            raise ValueError(f'{key}: the physical question, target or scope is empty.')
        _, digest = document(index.parent, row['protocol'])
        result, _ = document(index.parent, row['result'])
        pair = (row['protocol'], row['result'])
        if pair in pairs or pair[0] == pair[1]:
            raise ValueError(f'{key}: duplicated or self-referential comparison.')
        pairs.add(pair)
        claimed = []
        for field in ('protocol_sha256','registered_protocol_sha256','preregistered_protocol_sha256','preregistration_sha256','registration_sha256'):
            if field not in result:
                continue
            value = result[field]
            if isinstance(value, dict):
                path = 'docs/'+row['protocol']
                if path not in value:
                    raise ValueError(f'{key}: the measured protocol set omits its indexed protocol.')
                value = value[path]
            claimed.append(value)
        protocols = result.get('protocols')
        filename = Path(row['protocol']).name
        if isinstance(protocols, dict) and filename in protocols:
            claimed.append(protocols[filename])
        if claimed and any(v != digest for v in claimed):
            raise ValueError(f'{key}: native receipt refers to a different preregistered protocol.')
        verified += bool(claimed)
    return len(ids), verified


def include_sdist_evidence(source_root, destination):
    """Admit exactly the small, regular protocol/result JSON named in the staged index."""
    catalog = destination/'docs/benchmarks.json'
    rows = json.loads(catalog.read_bytes())['entries']
    expected = {row[k] for row in rows for k in ('protocol','result')}
    for relative in sorted(expected):
        if not approved(relative):
            raise ValueError('Invalid benchmark evidence path in source archive.')
        source = source_root/'docs'/relative
        if source.resolve()!=source or not source.is_file() or source.stat().st_size>1024*1024:
            raise ValueError('A registered source benchmark must be a regular, reviewed JSON file up to 1 MiB: '+relative)
        target = destination/'docs'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
    # Verify the bytes actually staged, including signed evidence where the producer recorded its protocol hash.
    return verify(catalog)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=ROOT/'docs/benchmarks.json')
    count, identities = verify(parser.parse_args().index)
    print(f'{count} benchmark records resolved. {identities} embed the verified SHA-256 of their protocol.')

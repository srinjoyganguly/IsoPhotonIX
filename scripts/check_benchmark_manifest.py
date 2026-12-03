"""Verify that each named benchmark resolves to its registered local protocol and result."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def document(root, relative):
    if not isinstance(relative, str) or not re.fullmatch(r'verification/[A-Za-z0-9._-]+\.json', relative):
        raise ValueError(f'Invalid benchmark evidence path {relative!r}.')
    path = root/relative
    if not path.is_file() or path.is_symlink() or path.resolve().parent != (root/'verification').resolve():
        raise ValueError(f'Absent or indirect benchmark evidence {relative!r}.')
    payload = path.read_bytes()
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
        if not isinstance(relative,str) or not re.fullmatch(r'verification/[A-Za-z0-9._-]+[.]json',relative):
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

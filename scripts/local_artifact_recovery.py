"""Preserve exact private build wrappers around content independently recoverable from Git and a rebuilt UI.

Used for previously generated local development packages. A recipe by itself is insufficient:
restoration also requires the recorded source history, zlib encoding and a verified matching frontend build.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
import tarfile
import zipfile
import zlib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return base64.b64encode(data).decode('ascii')


def decoded(value):
    return base64.b64decode(value, validate=True)


def git(*args):
    return subprocess.check_output(['git', *args])


def deflate(data, level):
    codec = zlib.compressobj(level, zlib.DEFLATED, -15)
    return codec.compress(data) + codec.flush()


def relative_name(name):
    if name.startswith('isophotonix/_app/'):
        return name.removeprefix('isophotonix/_app/')
    return name


def canonical_child(root, name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or str(path) != name or not name:
        raise ValueError('Invalid relative recovery path.')
    return root.joinpath(*path.parts)


def keep(recipe, name, content, frontend, tree):
    key = sha(content)
    if key in recipe['content']:
        return key
    path = relative_name(name)
    oid = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    if path.startswith('frontend/dist/'):
        suffix = path.removeprefix('frontend/dist/')
        if canonical_child(frontend, suffix).read_bytes() != content:
            raise ValueError(f'Fresh frontend build differs: {suffix}')
        source = {'frontend': suffix}
    elif oid in tree:
        source = {'git': oid}
    elif path.endswith('v012-calibrated-index.json'):
        source = {'compact': git('rev-parse', recipe['revision'] + ':docs/verification/v012-calibrated-index.json').decode().strip()}
    else:
        # Keep original generated packaging metadata or a small reviewed source snapshot
        # that objectively differed from the Git commit when an old sdist was assembled.
        allowed = ('.dist-info/' in name or '.egg-info/' in name or
                   path in ('setup.cfg', 'README.md', 'PKG-INFO') or path.startswith('tests/test_'))
        if not allowed or len(content) > 128_000:
            raise ValueError('Unaccounted build input, preserve the original package: ' + name)
        source = {'embedded_name': name, 'text': content.decode('utf-8')}
    recipe['content'][key] = source
    return key


def trace(archive, recipe, frontend, tree):
    raw = archive.read_bytes()
    info = {'name': archive.name, 'bytes': len(raw), 'sha256': sha(raw), 'segments': []}
    segments = info['segments']
    pos = 0
    if archive.suffix == '.whl':
        stream = raw
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for member in sorted(z.infolist(), key=lambda obj: obj.header_offset):
                offset = member.header_offset
                n, extra = struct.unpack_from('<HH', raw, offset+26)
                start = offset+30+n+extra
                content = z.read(member)
                original = raw[start:start+member.compress_size]
                if member.compress_type != zipfile.ZIP_DEFLATED:
                    raise ValueError('Unsupported historical wheel compression.')
                level = next((i for i in (6,9,1) if deflate(content,i) == original), None)
                if level is None:
                    raise ValueError('Original member DEFLATE stream cannot be reconstructed.')
                segments.append([encoded(stream[pos:start]), keep(recipe, member.filename, content, frontend, tree), level])
                pos = start+member.compress_size
    else:
        if raw[:3] != b'\x1f\x8b\x08' or raw[3] not in (0,8):
            raise ValueError('Unsupported gzip wrapper.')
        start = raw.index(0,10)+1 if raw[3] else 10
        stream = gzip.decompress(raw)
        if deflate(stream,9) != raw[start:-8]:
            raise ValueError('Original sdist DEFLATE stream cannot be reconstructed.')
        info['gzip'] = [encoded(raw[:start]), encoded(raw[-8:])]
        with tarfile.open(fileobj=io.BytesIO(stream), mode='r:') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.partition('/')[2]
                start = member.offset_data
                segments.append([encoded(stream[pos:start]), keep(recipe,name,stream[start:start+member.size],frontend,tree)])
                pos = start+member.size
    info['tail'] = encoded(stream[pos:])
    return info


def restore_bytes(recipe, frontend):
    from backend.evidence import compact_index
    content = {}
    for key, source in recipe['content'].items():
        if 'frontend' in source:
            data = canonical_child(frontend,source['frontend']).read_bytes()
        elif 'text' in source:
            data = source['text'].encode('utf-8')
        else:
            oid = source.get('git', source.get('compact'))
            if not isinstance(oid,str) or not re.fullmatch('[0-9a-f]{40}',oid):
                raise ValueError('Recovery requires a recorded Git blob identity.')
            data = git('cat-file','blob',oid)
            if 'compact' in source:
                data = compact_index(data)
        if sha(data) != key:
            raise ValueError('Recovery input failed its digest: '+key)
        content[key] = data
    for package in recipe['packages']:
        out = io.BytesIO()
        for prefix, key, *level in package['segments']:
            out.write(decoded(prefix))
            out.write(deflate(content[key],level[0]) if level else content[key])
        out.write(decoded(package['tail']))
        result=out.getvalue()
        if 'gzip' in package:
            header,trailer=package['gzip']
            result=decoded(header)+deflate(result,9)+decoded(trailer)
        if len(result)!=package['bytes'] or sha(result)!=package['sha256']:
            raise ValueError('Historical package cannot be restored exactly: '+package['name'])
        yield package['name'], result


def main():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation',choices=['record','verify','restore'])
    ap.add_argument('--recipe',required=True,type=Path)
    ap.add_argument('--frontend',required=True,type=Path)
    ap.add_argument('--revision')
    ap.add_argument('--artifacts',nargs='*',type=Path,default=[])
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.operation=='record':
        if not args.revision or not re.fullmatch('[0-9a-f]{7,40}',args.revision) or not args.artifacts:
            ap.error('Supply a historical commit and the local wheel/sdist.')
        revision=git('rev-parse',args.revision+'^{commit}').decode().strip()
        recipe={'schema':1,'revision':revision,'content':{},'packages':[]}
        tree={row.split()[2].decode() for row in git('ls-tree','-r',revision).splitlines()}
        for archive in args.artifacts:
            recipe['packages'].append(trace(archive,recipe,args.frontend,tree))
        list(restore_bytes(recipe,args.frontend))
        payload=json.dumps(recipe,separators=(',',':'),sort_keys=True).encode()
        with args.recipe.open('xb') as f:
            f.write(gzip.compress(payload,mtime=0))
    else:
        recipe=json.loads(gzip.decompress(args.recipe.read_bytes()))
        if args.operation=='restore' and (args.output is None or not args.output.is_dir()):
            ap.error('Supply an existing output directory.')
        for name, data in restore_bytes(recipe,args.frontend):
            if args.operation=='restore':
                if Path(name).name != name:
                    raise ValueError('Invalid package filename.')
                with (args.output/name).open('xb') as f:
                    f.write(data)
    print(json.dumps({'revision':recipe['revision'],'recipe_bytes':args.recipe.stat().st_size,
                     'verified_packages':{p['name']:p['sha256'] for p in recipe['packages']}}))


if __name__=='__main__':
    main()

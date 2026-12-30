"""Restore the immutable 68-file acquisition used for the two full vendor-grating geometries."""
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path, PurePosixPath

from .metric_grating_sources import BASE, SHARED, checked_json, restore
from .runtime import ROOT

SOURCE = BASE + '/vendor-source-members.json'
EXPORT = BASE + '/vendor-export-members.json'
TREE = '9fb6cbe57838170d0297cea88b720e0cee9e55562becc9b1edb65662e8721b06'
CASES = ('tidy3d-40','tidy3d-20','lumerical-40','lumerical-20')
EXPORT_NAMES = {'CREDITS.md','LICENSE','README.md','design.json','grating.ipynb',
                'licenses/FDTDX-MIT.txt','requirements.txt','run.py'}


def regular(root,name,limit):
    rel=PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or rel.as_posix()!=name:
        raise ValueError('Invalid relative acquisition path.')
    path=root/name
    if path.resolve()!=root.resolve()/name or not path.is_file() or path.stat().st_size>limit:
        raise ValueError('Missing, irregular or oversized acquisition source: '+name)
    return path.read_bytes()


def checked(data,row,name):
    if len(data)!=row['bytes'] or sha256(data).hexdigest()!=row['sha256']:
        raise ValueError('The measured source differs: '+name)
    return data


def apply_edits(original,edit):
    if sha256(original).hexdigest()!=edit['base_sha256']:
        raise ValueError('The historical source base differs.')
    lines=original.decode().splitlines(keepends=True)
    chunks=[];last=0
    for start,end,replacement in edit['replacements']:
        if not last<=start<=end<=len(lines):
            raise ValueError('Invalid or unordered historical source range.')
        chunks.extend(lines[last:start]);chunks.append(replacement);last=end
    chunks.extend(lines[last:])
    return ''.join(chunks).encode()


def sources(root=ROOT):
    index=checked_json(root/SOURCE,32*1024);rows=index['members']
    identity=json.dumps({k:v['sha256'] for k,v in rows.items()},sort_keys=True,separators=(',',':')).encode()
    if len(rows)!=68 or index['source_tree_sha256']!=TREE or sha256(identity).hexdigest()!=TREE:
        raise ValueError('The registered full-grating scientific source tree differs.')
    compact=restore('compact-40',root);out={};project=set()
    for name,row in rows.items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or path.parts[0] not in ('scripts','backend','docs') or row['bytes']>100*1024:
            raise ValueError('Invalid registered scientific source member.')
        if row['origin'] in ('project','project-edit'):
            data=regular(root,name,100*1024);project.add(name)
            if row['origin']=='project-edit':
                data=apply_edits(data,index['edits'][name])
        elif row['origin']=='compact':
            data=compact[name]
        elif row['origin']=='historical':
            data=index['historical'][name].encode()
        elif row['origin']=='edit':
            data=apply_edits(compact[name],index['edits'][name])
        else:
            raise ValueError('Unknown signed source origin.')
        out[name]=checked(data,row,name)
    if sum(map(len,out.values()))>600*1024:
        raise ValueError('The registered historical grating source exceeds its budget.')
    return out,project


def project_files(root=ROOT):
    """Return only live scientific files which must accompany the indexed historical sources."""
    _,paths=sources(root)
    return paths


def observation_body(root, name, limit):
    """Read one signed observation with the same bounded logical bytes in source and wheel."""
    packed = name + ".gz"
    if (root / name).is_file():
        if (root / packed).exists():
            raise ValueError("A scientific observation has two competing storage forms.")
        return name, regular(root,name,limit)
    encoded = regular(root,packed,limit)
    with gzip.GzipFile(fileobj=io.BytesIO(encoded)) as stream:
        data=stream.read(limit+1)
    if len(data)>limit:
        raise ValueError("Expanded finite-grating observation exceeds the registered size.")
    return packed,data


def observation_files(root=ROOT):
    """Validate and include exactly the compact, signed full-device results available in this release."""
    index_path='docs/verification/finite-fiber-metric-observations.json'
    index=json.loads(regular(root,index_path,64*1024))
    if index['source_tree_sha256']!=TREE or index['schema']!=1:
        raise ValueError('Wrong grating observation or source generation.')
    chosen={index_path,'docs/verification/finite-fiber-metric-memory.json'}
    regular(root,'docs/verification/finite-fiber-metric-memory.json',96*1024)
    for group in ('cases','transients'):
        for case,row in index.get(group,{}).items():
            if case not in CASES:raise ValueError('Unknown measured device or mesh.')
            geometry,mesh=case.split('-')
            assets=([(f'docs/verification/finite-fiber-metric-{geometry}-{mesh}nm.json',row['result_sha256']),
                     (BASE+'/'+case+'-field.json',row['field_sha256'])] if group=='cases' else
                    [(BASE+'/'+case+'-transient.json',row['export_sha256'])])
            for name,digest in assets:
                stored,body=observation_body(root,name,160*1024)
                if sha256(body).hexdigest()!=digest:
                    raise ValueError('The compact signed observation changed: '+name)
                chosen.add(stored)
    return chosen


def vendor_export(case,root=ROOT):
    """Return the original offline Python/notebook archive. All four declared hashes are precomputed."""
    from scripts.export_metric_grating import archive
    if case not in CASES:
        raise ValueError('Choose one registered full grating and mesh.')
    index=checked_json(root/EXPORT,24*1024)
    row=index['cases'][case]
    if set(row['members'])!=EXPORT_NAMES:
        raise ValueError('Unexpected vendor export entry.')
    compact=checked_json(root/BASE/'compact-40-export.json',64*1024)['members']
    shared=checked_json(root/SHARED,320*1024)['members']
    files={'source/'+k:v for k,v in sources(root)[0].items()}
    for name,digest in row['members'].items():
        item=index['common'][digest]
        if 'compact_export' in item:
            if item['compact_export']!=name:
                raise ValueError('Mismatched historical wrapper name.')
            prior=compact[name]
            data=(shared[prior['shared']]['text'] if 'shared' in prior else prior['text']).encode()
        elif 'project' in item:
            if item['project'] not in ('CREDITS.md','scripts/rectilinear_grating_replay.py'):
                raise ValueError('Unrecognized project member in the replay wrapper.')
            data=regular(root,item['project'],64*1024)
        else:
            data=item['text'].encode()
        files[name]=checked(data,dict(bytes=item['bytes'],sha256=digest),name)
    result=archive(files)
    if sha256(result).hexdigest()!=row['sha256']:
        raise ValueError('The restored grating export differs from the original acquisition package.')
    return result

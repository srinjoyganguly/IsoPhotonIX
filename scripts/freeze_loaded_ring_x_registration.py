"""Pin the local numerical/script dependency closure while other project areas keep changing."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from scripts.loaded_ring_x_registration import registered_input


def sha(content):return hashlib.sha256(content).hexdigest()


def inputs(root, direction=False):
    from scripts.ring_stage_provenance import RING_SOURCE_FILES
    stack=set(Path(p) for p in RING_SOURCE_FILES)
    stack.update(Path('scripts')/(name+'.py') for name in ('run_loaded_ring_x_registration',
        'loaded_ring_x_registration','qualify_loaded_ring_x_registration','loaded_ring_x_spectra',
        'freeze_loaded_ring_x_registration','reciprocal_ring_wall','grating_cuda_identity','profile_ring_wall_memory'))
    if direction:
        stack.update(Path('scripts')/(n+'.py') for n in ('loaded_ring_direction','loaded_ring_direction_analysis'))
    root_modules={'backend','scripts','isophotonix'}
    seen=set()
    while stack:
        p=stack.pop()
        if p in seen:continue
        seen.add(p);tokens=list(p.with_suffix('').parts)
        if tokens[0]=='src':tokens=tokens[1:]
        for node in ast.walk(ast.parse((root/p).read_bytes())):
            if isinstance(node,ast.Import):names=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom):
                prefix=tokens[:len(tokens)-node.level] if node.level else []
                base='.'.join([*prefix,*([node.module] if node.module else [])])
                names=[base,*[base+'.'+x.name for x in node.names]]
            else:continue
            for name in names:
                bits=name.split('.')
                if bits[0] not in root_modules:continue
                if bits[0]=='isophotonix':bits=['src',*bits]
                module=Path(*bits)
                for candidate in (module.with_suffix('.py'),module/'__init__.py'):
                    if (root/candidate).is_file():stack.add(candidate)
                for directory in module.parents:
                    init=directory/'__init__.py'
                    if (root/init).is_file():stack.add(init)
    docs=root/'docs/verification'
    for n in ('loaded-ring-x-registration-protocol','loaded-ring-x-registration-memory-protocol',
              'v014-ring3d-lumerical-r20-t3200-reciprocal-wall','v014-ring3d-lumerical-r24-t3200-reciprocal-wall',
              'v014-ring-memory-lumerical-r24-reciprocal','isolated-ring-vendor-references'):
        p=docs/(n+'.json')
        if not p.is_file():registered_input(p)
        seen.add(p.relative_to(root))
    if direction:
        seen.update(Path('docs/verification')/n for n in ('loaded-ring-direction-protocol.json','loaded-ring-direction-analysis-protocol.json'))
    return sorted(seen)


def freeze(root,directory,direction=False):
    directory.mkdir(parents=True,exist_ok=True);zip_path=directory/'registered-numerics.zip';stage=directory/'frozen-source'
    if zip_path.exists() or stage.exists():raise FileExistsError('Use the existing verified freeze or choose a new directory.')
    stage.mkdir();files=inputs(root,direction);hashes={}
    with ZipFile(zip_path,'x',compression=ZIP_DEFLATED) as z:
        for p in files:
            b=registered_input(root/p);hashes[p.as_posix()]=sha(b)
            target=stage/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
            info=ZipInfo(p.as_posix());info.compress_type=ZIP_DEFLATED;z.writestr(info,b)
        manifest={'files':hashes,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                  'scope':'Content-addressed complete local Python imports and required native/Ansys evidence manifests. The file digests capture working tree content independently of the recorded Git HEAD. The commercial FSP/S inputs are independently hashed and supplied by the caller.'}
        info=ZipInfo('frozen-manifest.json');info.compress_type=ZIP_DEFLATED
        b=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode();z.writestr(info,b);(stage/'frozen-manifest.json').write_bytes(b)
    with ZipFile(zip_path) as z:
        if z.testzip() is not None:raise ValueError('Frozen worker archive CRC failure.')
        for p,identity in hashes.items():
            if sha((stage/p).read_bytes())!=identity or sha(z.read(p))!=identity:raise ValueError('Frozen worker mismatch: '+p)
    print('Frozen',len(files),'files',zip_path.stat().st_size,'bytes SHA256',sha(zip_path.read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True,type=Path)
    p.add_argument('--directional',action='store_true',help='Also freeze the matched internal ring observers and signed-field analysis.')
    a=p.parse_args();freeze(Path(__file__).resolve().parents[1],a.directory.resolve(),a.directional)

"""Generate an editable finite etched strip/rib coupon from a process recipe and optional local GDS mask."""
import base64
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.etch_profile import prepare_profile,example_profile,measured_die_corner
from backend.gds_exchange import MAX_GDS_BYTES
from backend.project import parse_json

__all__=['example_profile','fabricate_profile','measured_die_corner']


def fabricate_profile(recipe,*,target,mask=None,process=None,top_cell=None,resolution=24,duration_fs=35.,wavelength_um=1.55):
    data=dict(recipe=recipe,target=target,process=process,top_cell=top_cell,resolution=resolution,duration_fs=duration_fs,wavelength_um=wavelength_um)
    if mask is not None:
        with Path(mask).open('rb') as source:raw=source.read(MAX_GDS_BYTES+1)
        if len(raw)>MAX_GDS_BYTES:raise ValueError('GDS mask exceeds 4 MiB.')
        data['gds_base64']=base64.b64encode(raw).decode()
    return prepare_profile(data)


def _document(path):
    with path.open('rb') as f:return parse_json(f.read(4*1024**2+1))


def _publish(documents):
    """Stage each complete sibling file before linking any destination. No replacement."""
    staged=[]
    published=[]
    try:
        for path,document in documents:
            stream=NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix='.isophotonix-etch-',delete=False)
            temporary=Path(stream.name);staged.append((temporary,path))
            with stream:
                json.dump(document,stream,indent=2,ensure_ascii=False,allow_nan=False)
                stream.write('\n');stream.flush();os.fsync(stream.fileno())
        for temporary,path in staged:
            os.link(temporary,path)
            published.append((temporary,path))
    except BaseException:
        for temporary,path in reversed(published):
            try:
                if temporary.samefile(path):path.unlink()
            except FileNotFoundError:pass
        raise
    finally:
        for temporary,_ in staged:temporary.unlink(missing_ok=True)


def add_cli(commands):
    sub=commands.add_parser('fabricate',help='make a finite 3D etched strip or rib cross-section from a protected mask')
    actions=sub.add_subparsers(dest='operation',required=True)
    corner=actions.add_parser('measured-corner',help='derive an etched recipe from paired measured die means')
    corner.add_argument('--die',required=True,choices=('center','edge'))
    corner.add_argument('--record',type=Path,required=True,help='new measurement and assumption receipt')
    corner.add_argument('-o','--output',type=Path,required=True)
    example=actions.add_parser('example');example.add_argument('-o','--output',type=Path,required=True)
    build=actions.add_parser('build');build.add_argument('recipe',type=Path);build.add_argument('--target',choices=['meep/cpu'],required=True)
    build.add_argument('--mask',type=Path);build.add_argument('--process',type=Path);build.add_argument('--top-cell')
    build.add_argument('--resolution',type=int,default=24);build.add_argument('--duration-fs',type=float,default=35)
    build.add_argument('--wavelength-um',type=float,default=1.55);build.add_argument('--output','-o',required=True,type=Path)
    build.add_argument('--record',type=Path,help='additional new JSON file containing normalized recipe, mask identity, dimensions and estimate')


def run_cli(args):
    if args.operation=='measured-corner':
        if args.output.resolve()==args.record.resolve():raise ValueError('Choose distinct recipe and record files.')
        recipe,record=measured_die_corner(args.die)
        _publish([(args.output,recipe),(args.record,record)])
        return 0
    if args.operation=='example':_publish([(args.output,example_profile())]);return 0
    if args.record and args.record.resolve()==args.output.resolve():raise ValueError('Choose two distinct new files.')
    result=fabricate_profile(_document(args.recipe),target=args.target,mask=args.mask,
        process=_document(args.process) if args.process else None,top_cell=args.top_cell,
        wavelength_um=args.wavelength_um,resolution=args.resolution,duration_fs=args.duration_fs)
    documents=[(args.output,result['project'])]
    if args.record:
        documents.append((args.record,{k:result[k] for k in ('recipe','report','mask_provenance','estimate')}))
    _publish(documents)
    return 0

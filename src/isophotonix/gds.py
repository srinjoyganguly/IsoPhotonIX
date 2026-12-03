"""Exchange editable geometry with local GDSII mask files. All spatial coordinates use µm."""
import base64
import json
from pathlib import Path

from ._resources import activate_backend
activate_backend()
from backend.gds_exchange import MAX_GDS_BYTES
from backend.gds_worker import dispatch
from backend.process_stack import suggest_process, validate_process

__all__=['export_gds','import_gds','check_mask_drc','suggest_process','validate_process']


def export_gds(geometry,process,path,*,sidecar_path=None,hierarchy=None):
    """Create a GDS and optional identity file without overwriting existing files."""
    mask=Path(path)
    identity=Path(sidecar_path) if sidecar_path is not None else None
    if identity is not None and identity.resolve()==mask.resolve():
        raise ValueError('Choose distinct mask and identity filenames.')
    if mask.exists() or (identity is not None and identity.exists()):
        raise FileExistsError('A selected GDS or identity output already exists.')
    result=dispatch('export',{'geometry':geometry,'process':process,'hierarchy':hierarchy})
    created=[]
    try:
        for target,data in [(mask,base64.b64decode(result['gds_base64'],validate=True)),
                            (identity,json.dumps(result['sidecar'],indent=2,allow_nan=False).encode()+b'\n')]:
            if target is None:continue
            with target.open('xb') as stream:
                created.append(target)
                stream.write(data)
    except BaseException:
        for target in created:target.unlink(missing_ok=True)
        raise
    return result['report']


def import_gds(path,process,*,sidecar=None,top_cell=None):
    """Read bounded GDS data using an explicit process stack; sidecar is a parsed JSON document."""
    with Path(path).open('rb') as stream:data=stream.read(MAX_GDS_BYTES+1)
    if len(data)>MAX_GDS_BYTES:raise ValueError('GDS file exceeds 4 MiB.')
    return dispatch('import',{'gds_base64':base64.b64encode(data).decode(),'process':process,
                              'sidecar':sidecar,'top_cell':top_cell})

def check_mask_drc(geometry, process, rules, *, hierarchy=None):
    """Run a user-specified mask rule deck on the exact local GDS stream. Dimensions use µm."""
    return dispatch('drc', {'geometry':geometry,'process':process,'rules':rules,'hierarchy':hierarchy})


def add_cli(commands):
    parser=commands.add_parser('gds',help='exchange local GDSII masks with explicit physical process layers')
    sub=parser.add_subparsers(dest='operation',required=True)
    for action in ('stack','export','import','drc'):
        command=sub.add_parser(action)
        command.add_argument('input',type=Path,help='GDS file for import; editable project or geometry JSON otherwise')
        command.add_argument('--output','-o',type=Path,required=True,help='new output file, never overwrites')
        if action!='stack':
            command.add_argument('--process',type=Path,required=True,help='reviewed version-1 process mapping JSON')
        if action in ('export','import'):
            command.add_argument('--sidecar',type=Path,help='identity JSON to create (export) or read (import)')
        if action=='drc':command.add_argument('--rules',required=True,type=Path,help='user mask rule deck JSON')
        if action=='import':command.add_argument('--top-cell',help='root for a multi-cell library')


def run_cli(args):
    from backend.project import MAX_PROJECT_BYTES,normalize_project,parse_json
    def read_json(path):
        with path.open('rb') as f:data=f.read(MAX_PROJECT_BYTES+1)
        return parse_json(data)
    if args.output.exists():raise FileExistsError('Output already exists.')
    if args.operation=='import':
        stack=read_json(args.process)
        result=import_gds(args.input,stack,top_cell=args.top_cell,sidecar=read_json(args.sidecar) if args.sidecar else None)
        document=normalize_project(result['geometry']).model_dump()
        document.update(schema_version=2,process=result['process'],gds_hierarchy=result['hierarchy'])
        from isophotonix.project import save_project
        save_project(normalize_project(document),args.output)
        print(json.dumps(result['report'],indent=2))
        return 0
    document=normalize_project(read_json(args.input)).model_dump()
    if args.operation=='drc':
        result=check_mask_drc(document['geometry'],read_json(args.process),read_json(args.rules),hierarchy=document.get('gds_hierarchy'))
        with args.output.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(result['status'],result['total_violations'],'violations');return 0
    if args.operation=='stack':
        proposed=suggest_process(document['geometry'])
        with args.output.open('x') as stream:
            json.dump(proposed,stream,indent=2,allow_nan=False)
            stream.write('\n')
    else:
        report=export_gds(document['geometry'],read_json(args.process),args.output,sidecar_path=args.sidecar,
                          hierarchy=document.get('gds_hierarchy'))
        print(json.dumps(report,indent=2))
    return 0

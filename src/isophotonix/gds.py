"""Exchange editable geometry with local GDSII mask files. All spatial coordinates use µm."""
import base64
import json
from pathlib import Path

from ._resources import activate_backend
activate_backend()
from backend.gds_exchange import MAX_GDS_BYTES
from backend.gds_worker import dispatch
from backend.process_stack import suggest_process, validate_process

__all__=['export_gds','import_gds','check_mask_drc','mask_to_ports','suggest_process','validate_process']


def export_gds(geometry,process,path,*,sidecar_path=None,hierarchy=None):
    """Create a GDS and optional identity file without overwriting existing files."""
    mask=Path(path)
    identity=Path(sidecar_path) if sidecar_path is not None else None
    if identity is not None and identity.resolve()==mask.resolve():
        raise ValueError('Choose distinct mask and identity filenames.')
    if mask.exists() or (identity is not None and identity.exists()):
        raise FileExistsError('A selected GDS or identity output already exists.')
    oasis = mask.suffix.lower() in ('.oas', '.oasis')
    key = 'oasis_base64' if oasis else 'gds_base64'
    result=dispatch('export-oasis' if oasis else 'export',{'geometry':geometry,'process':process,'hierarchy':hierarchy})
    created=[]
    try:
        for target,data in [(mask,base64.b64decode(result[key],validate=True)),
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
    oasis = data.startswith(b'%SEMI-OASIS\r\n') or Path(path).suffix.lower() in ('.oas', '.oasis')
    key = 'oasis_base64' if oasis else 'gds_base64'
    return dispatch('import-oasis' if oasis else 'import',{key:base64.b64encode(data).decode(),'process':process,
                              'sidecar':sidecar,'top_cell':top_cell})

def check_mask_drc(geometry, process, rules, *, hierarchy=None):
    """Run a user-specified mask rule deck on the exact local GDS stream. Dimensions use µm."""
    return dispatch('drc', {'geometry':geometry,'process':process,'rules':rules,'hierarchy':hierarchy})


def mask_to_ports(path, process, rules, template, *, top_cell=None):
    """Build a finite-height modal project and provenance from the exact, rule-checked bare GDS.

    The single-study template supplies the transverse domain, cladding and numerical
    settings. The physical mask and its explicit layer stack supply every core rail.
    """
    import hashlib
    import math
    from backend.project import normalize_project, canonical_bytes, ProjectPortSettings
    document = normalize_project(template.model_dump() if hasattr(template,'model_dump') else template)
    if len(document.studies)!=1 or not isinstance(document.studies[0].settings,ProjectPortSettings):
        raise ValueError('Select a template containing one finite-height modal study.')
    selected = document.studies[0]
    if selected.settings.substrate_object_id is not None:
        raise ValueError('This single-layer mask workflow requires a template with no substrate.')
    with Path(path).open('rb') as stream:
        raw=stream.read(MAX_GDS_BYTES+1)
    if len(raw)>MAX_GDS_BYTES:
        raise ValueError('GDS file exceeds 4 MiB.')
    fmt = 'oasis' if raw.startswith(b'%SEMI-OASIS') or Path(path).suffix.lower() in ('.oasis','.oas') else 'gds'
    action = 'physical-oasis-mask' if fmt == 'oasis' else 'physical-mask'
    imported = dispatch(action,{fmt+'_base64':base64.b64encode(raw).decode(),'process':process,'rules':rules,'top_cell':top_cell})
    scene,stack,drc=imported['geometry'],imported['process'],imported['drc']
    if len(stack['layers'])!=1 or len(drc['layers'])!=1 or 'thickness' not in drc['layers'][0]['checks']:
        raise ValueError('Provide one physical core layer and explicit width, spacing and thickness rules.')
    if drc['status']!='pass':
        raise ValueError(f"Mask rules {drc['status']}: {drc['total_violations']} violation(s); no modal project created.")
    if len(scene['objects']) not in (1,2,3):
        raise ValueError('The modal mask must contain one, two or three disjoint rectangular rails.')
    for obj in scene['objects']:
        if obj['kind']!='polygon' or obj['holes'] or obj['rotation_deg']!=0 or len(obj['vertices'])!=4:
            raise ValueError('Only four-corner axis-aligned rectangular rails are supported.')
        half_x,half_y=obj['size']['x']/2,obj['size']['y']/2
        expected=[(x,y) for x in (-half_x,half_x) for y in (-half_y,half_y)]
        if any(not any(abs(v['x']-x)<1e-10 and abs(v['y']-y)<1e-10 for v in obj['vertices']) for x,y in expected):
            raise ValueError('A mask rail is not an axis-aligned rectangle.')
        obj.update(kind='box')
        del obj['vertices'],obj['holes']
    rails=sorted(scene['objects'], key=lambda o:o['position']['x'])
    xmin=rails[0]['position']['x']-rails[0]['size']['x']/2
    xmax=rails[-1]['position']['x']+rails[-1]['size']['x']/2
    if not math.isclose(-xmin,xmax,rel_tol=0,abs_tol=1e-8):
        raise ValueError('The physical device must be centred on x=0, with rails reaching both longitudinal boundaries.')
    scene['domain']={**document.geometry['domain'],'x':xmax-xmin}
    settings=selected.settings.model_dump()
    settings.update(core_object_ids=[o['id'] for o in rails], substrate_object_id=None)
    identity=hashlib.sha256(canonical_bytes([drc[fmt+'_sha256'],drc['rules_sha256'],drc['process_sha256'],document.model_dump(),imported['report']['top_cell']])).hexdigest()[:32]
    project=normalize_project(dict(schema='isophotonix-project',schema_version=2,id=identity,name=scene['name'],
        geometry=scene,process=stack,gds_hierarchy=imported['hierarchy'],studies=[{'id':selected.id,'name':selected.name,'settings':settings}]))
    compiled=project.compile()
    receipt={'schema':'isophotonix-mask-to-ports','schema_version':1,'project_sha256':hashlib.sha256(canonical_bytes(project.model_dump())).hexdigest(),
             'template_sha256':hashlib.sha256(canonical_bytes(document.model_dump())).hexdigest(),
             'native_config_sha256':hashlib.sha256(canonical_bytes(compiled.model_dump())).hexdigest(),
             fmt+'_import':imported['report'],'drc':drc,'device_kind':compiled.device_kind,'reference_planes':compiled.layout(),
             'rail_bounds_um':[[r['position']['x']-r['size']['x']/2,r['position']['x']+r['size']['x']/2] for r in rails]}
    return project.model_dump(),receipt


def add_cli(commands):
    parser=commands.add_parser('gds',help='exchange GDSII and OASIS masks with explicit physical process layers')
    sub=parser.add_subparsers(dest='operation',required=True)
    public=sub.add_parser('ebeam-drc',help='run the complete public SiEPIC EBeam deck in local KLayout')
    public.add_argument('input',type=Path)
    public.add_argument('--top-cell',help='cell to check; a unique top cell is selected automatically')
    public.add_argument('-o','--output',required=True,type=Path)
    public.add_argument('--bundle',action='store_true',help='write the self-contained Python and notebook replay ZIP')
    lvs=sub.add_parser('lvs',help='compare named physical abutting pins with the schematic')
    lvs.add_argument('input',type=Path)
    lvs.add_argument('--schematic',required=True,type=Path)
    lvs.add_argument('-o','--output',required=True,type=Path)
    for action in ('stack','export','import','drc','to-ports'):
        command=sub.add_parser(action)
        command.add_argument('input',type=Path,help='GDSII or OASIS file for import or to-ports; editable project or geometry JSON otherwise')
        command.add_argument('--output','-o',type=Path,required=True,help='new output file, never overwrites')
        if action!='stack':
            command.add_argument('--process',type=Path,required=True,help='reviewed version-1 process mapping JSON')
        if action in ('export','import'):
            command.add_argument('--sidecar',type=Path,help='identity JSON to create (export) or read (import)')
        if action in ('drc','to-ports'):command.add_argument('--rules',required=True,type=Path,help='user mask rule deck JSON')
        if action=='to-ports':
            command.add_argument('--template',required=True,type=Path,help='single modal study defining cladding, transverse domain and solver settings')
            command.add_argument('--receipt',required=True,type=Path,help='new geometry and KLayout provenance JSON')
        if action in ('import','to-ports'):command.add_argument('--top-cell',help='root for a multi-cell library')


def run_cli(args):
    from backend.project import MAX_PROJECT_BYTES,normalize_project,parse_json
    def read_json(path):
        with path.open('rb') as f:data=f.read(MAX_PROJECT_BYTES+1)
        return parse_json(data)
    if args.output.exists():raise FileExistsError('Output already exists.')
    if args.operation=='ebeam-drc':
        from backend.public_mask_rules import check
        from backend.public_mask_export import bundle
        with args.input.open('rb') as source:
            raw=source.read(MAX_GDS_BYTES+1)
        result=check(raw,args.top_cell)
        data=bundle(raw,result) if args.bundle else (json.dumps(result,indent=2,allow_nan=False)+chr(10)).encode()
        with args.output.open('xb') as f:f.write(data)
        print(result['status'],result['total_markers'],'native markers')
        return 0 if result['status']=='pass' else 1
    if args.operation=='lvs':
        with args.input.open('rb') as source:raw=source.read(MAX_GDS_BYTES+1)
        if len(raw)>MAX_GDS_BYTES:raise ValueError('Mask exceeds 4 MiB.')
        action='lvs-oasis' if raw.startswith(b'%SEMI-OASIS') else 'lvs'
        checked=dispatch(action,{'mask_base64':base64.b64encode(raw).decode(),'schematic':read_json(args.schematic)})
        with args.output.open('x') as f:json.dump(checked,f,indent=2,allow_nan=False);f.write('\n')
        print(checked['status'])
        return 0 if checked['status']=='pass' else 1
    if args.operation=='to-ports':
        if args.receipt.resolve()==args.output.resolve() or args.receipt.exists():
            raise FileExistsError('Choose distinct new output and receipt paths.')
        project,receipt=mask_to_ports(args.input,read_json(args.process),read_json(args.rules),read_json(args.template),top_cell=args.top_cell)
        created=[]
        try:
            for path,record in [(args.output,project),(args.receipt,receipt)]:
                with path.open('x',encoding='utf-8') as stream:
                    created.append(path)
                    json.dump(record,stream,indent=2,allow_nan=False)
                    stream.write('\n')
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        return 0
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

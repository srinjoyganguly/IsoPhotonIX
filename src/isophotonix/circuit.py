"""Portable network simulation, with explicit complex modal bases and physical reference planes."""
from ._resources import activate_backend
activate_backend()
from backend.compact_network import solve_circuit
from backend.calibrated_network import model_from_calibration,reduce_hierarchy,compare_hierarchy
from backend.circuit_models import model_from_job,network_bundle
from backend.optical_touchstone import export_touchstone,import_touchstone
from backend.direct_circuit import compare_direct
from backend.port_sampling import port_sampling
from backend.hierarchy_export import bundle as hierarchy_bundle
from .comparison_export import comparison_bundle

__all__=['port_sampling','solve_circuit','model_from_calibration','reduce_hierarchy','compare_hierarchy','export_touchstone','import_touchstone','model_from_job','network_bundle','compare_direct','comparison_bundle','hierarchy_bundle']

def add_cli(commands):
    from pathlib import Path
    group=commands.add_parser('circuit',help='compose measured complex scattering models at their native reference planes')
    commands=group.add_subparsers(dest='operation',required=True)
    grid=commands.add_parser('port-grid',help='inspect transverse Meep eigenmode sampling and centered aperture bounds')
    grid.add_argument('--resolution',required=True,type=float,help='equal Yee and port resolution in cells per µm')
    grid.add_argument('--aperture-um',nargs=2,type=float,required=True,metavar=('Y','Z'))
    grid.add_argument('-o','--output',type=Path,help='optional new JSON file')
    fullwave=commands.add_parser('export-fullwave-example',help='export the original four-port finite-height Meep example and executable notebook')
    fullwave.add_argument('-o','--output',required=True,type=Path,help='new local ZIP archive')
    for op in ('model','model-from-calibration','reduce-hierarchy','export-hierarchy','compare-hierarchy','touchstone-export','touchstone-import','solve','export','compare-direct','export-comparison'):
        sub=commands.add_parser(op)
        sub.add_argument('input',type=Path,help='completed native job directory for model, else a versioned circuit JSON')
        if op.startswith('touchstone-'):
            sub.add_argument('--basis',required=True,type=Path,help='matching native optical basis and invalid-bin record')
        if op in ('reduce-hierarchy','compare-hierarchy','export-hierarchy'):
            sub.add_argument('--placements',required=True,type=Path,help='JSON mapping of child names to physical x origins in µm')
            if op!='export-hierarchy':sub.add_argument('--name',default='Measured subcircuit')
        if op=='export-hierarchy':
            sub.add_argument('--mask',required=True,type=Path,help='original physical GDSII or OASIS mask')
            sub.add_argument('--schematic',required=True,type=Path,help='expected physical pin connectivity JSON')
        if op in ('compare-direct','compare-hierarchy','export-comparison'):
            sub.add_argument('reference',type=Path,help='native full-device compact model JSON')
            for key,default in [('power-tolerance',.035),('complex-tolerance',.06),('phase-tolerance-rad',.12),('weak-power-threshold',.02),('weak-complex-tolerance',.04)]:
                sub.add_argument('--'+key,type=float,default=default)
        sub.add_argument('-o','--output',required=op in ('touchstone-export','touchstone-import','model','model-from-calibration','reduce-hierarchy','export-hierarchy','export','export-comparison'),type=Path,help='new output file')


def run_cli(args):
    import json
    from backend.project import parse_json,MAX_PROJECT_BYTES
    if args.output is not None and args.output.exists():raise FileExistsError('Output already exists.')
    if args.operation=='export-fullwave-example':
        from backend.hierarchy_export import fullwave_example
        data=fullwave_example()
        with args.output.open('xb') as stream:
            stream.write(data)
        return 0
    if args.operation=='port-grid':
        value=port_sampling(args.resolution,args.aperture_um)
    elif args.operation=='touchstone-import':
        with args.input.open('rb') as stream:raw=stream.read(6*1024*1024+1)
        with args.basis.open('rb') as stream:basis=parse_json(stream.read(MAX_PROJECT_BYTES+1))
        value=import_touchstone(raw,basis)
    elif args.operation=='model-from-calibration':
        value=model_from_calibration(args.input)
    elif args.operation=='model':
        value=model_from_job(args.input)
    else:
        with args.input.open('rb') as f:data=parse_json(f.read(MAX_PROJECT_BYTES+1))
        if args.operation=='touchstone-export':
            if args.basis.exists() or args.basis.resolve()==args.output.resolve():
                raise FileExistsError('Choose distinct new native network and basis files.')
            raw,basis=export_touchstone(data)
            created=[]
            try:
                for path,payload in ((args.output,raw),(args.basis,(json.dumps(basis,indent=2,allow_nan=False)+'\n').encode())):
                    with path.open('xb') as f:
                        created.append(path);f.write(payload)
            except BaseException:
                for path in created:path.unlink(missing_ok=True)
                raise
            return 0
        if args.operation=='export-hierarchy':
            with args.placements.open('rb') as f:placements=parse_json(f.read(MAX_PROJECT_BYTES+1))
            with args.schematic.open('rb') as f:schematic=parse_json(f.read(MAX_PROJECT_BYTES+1))
            with args.mask.open('rb') as f:mask=f.read(4*1024*1024+1)
            payload=hierarchy_bundle(data,placements,mask=mask,schematic=schematic)
            with args.output.open('xb') as f:f.write(payload)
            return 0
        if args.operation=='export':
            bundle=network_bundle(data)
            with args.output.open('xb') as stream:stream.write(bundle)
            return 0
        if args.operation in ('compare-direct','compare-hierarchy','export-comparison'):
            with args.reference.open('rb') as f:direct=parse_json(f.read(MAX_PROJECT_BYTES+1))
            keys=('power_tolerance','complex_tolerance','phase_tolerance_rad','weak_power_threshold','weak_complex_tolerance')
            limits={key:getattr(args,key) for key in keys}
            if args.operation=='export-comparison':
                blob=comparison_bundle(data,direct,**limits)
                with args.output.open('xb') as stream:stream.write(blob)
                return 0
            if args.operation=='compare-hierarchy':
                with args.placements.open('rb') as f:placements=parse_json(f.read(MAX_PROJECT_BYTES+1))
                value=compare_hierarchy(data,direct,placements,**limits)
            else:
                value=compare_direct(data,direct,**limits)
        elif args.operation=='reduce-hierarchy':
            with args.placements.open('rb') as f:placements=parse_json(f.read(MAX_PROJECT_BYTES+1))
            value=reduce_hierarchy(data,placements,name=args.name)
        else:
            value=solve_circuit(data)
    result=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if args.output is None:print(result,end='')
    else:
        with args.output.open('x') as stream:stream.write(result)
    return 0

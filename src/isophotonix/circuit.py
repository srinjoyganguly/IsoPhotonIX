"""Portable network simulation, with explicit complex modal bases and physical reference planes."""
from ._resources import activate_backend
activate_backend()
from backend.compact_network import solve_circuit
from backend.circuit_models import model_from_job,network_bundle

__all__=['solve_circuit','model_from_job','network_bundle']

def add_cli(commands):
    from pathlib import Path
    group=commands.add_parser('circuit',help='compose measured complex scattering models at their native reference planes')
    commands=group.add_subparsers(dest='operation',required=True)
    for op in ('model','solve','export'):
        sub=commands.add_parser(op)
        sub.add_argument('input',type=Path,help='completed native job directory for model, else a versioned circuit JSON')
        sub.add_argument('-o','--output',required=op!='solve',type=Path,help='new output file')


def run_cli(args):
    import json
    from backend.project import parse_json,MAX_PROJECT_BYTES
    if args.output is not None and args.output.exists():raise FileExistsError('Output already exists.')
    if args.operation=='model':
        value=model_from_job(args.input)
    else:
        with args.input.open('rb') as f:data=parse_json(f.read(MAX_PROJECT_BYTES+1))
        if args.operation=='export':
            bundle=network_bundle(data)
            with args.output.open('xb') as stream:stream.write(bundle)
            return 0
        value=solve_circuit(data)
    result=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if args.output is None:print(result,end='')
    else:
        with args.output.open('x') as stream:stream.write(result)
    return 0

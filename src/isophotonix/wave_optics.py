"""Author scalar wave-optics projects and inspect measured angular-spectrum planes locally."""
import json
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.project import normalize_project
from backend.scalar_wave import example_wave
from backend.scalar_wave_results import response

__all__=['new_wave_project','read_wave_plane']


def new_wave_project(kind='gaussian',*,device,rms_waves=None,axis_deg=None):
    cfg=example_wave(kind).model_dump()
    if rms_waves is not None or axis_deg is not None:
        if kind!='astigmatism':raise ValueError('Wavefront coefficients require a primary-astigmatism project.')
        if rms_waves is not None:cfg['aberration']['rms_waves']=rms_waves
        if axis_deg is not None:cfg['aberration']['axis_deg']=axis_deg
    cfg['device']=device
    return normalize_project(cfg)


def read_wave_plane(directory,plane=0,*,samples=128):
    return response(Path(directory),plane,samples)


def add_cli(commands):
    cmd=commands.add_parser('wave',help='design a homogeneous scalar optical bench or inspect measured transverse fields')
    actions=cmd.add_subparsers(dest='operation',required=True)
    create=actions.add_parser('example');create.add_argument('kind',choices=['gaussian','circle','slit','astigmatism'])
    create.add_argument('--device',required=True,choices=['cpu','gpu']);create.add_argument('-o','--output',required=True,type=Path)
    create.add_argument('--rms-waves',type=float,help='signed RMS optical path error in vacuum wavelengths')
    create.add_argument('--axis-deg',type=float,help='orientation from +x toward +y, degrees')
    inspect=actions.add_parser('plane');inspect.add_argument('run',type=Path);inspect.add_argument('--index',type=int,default=0)
    inspect.add_argument('--samples',default=128,type=int);inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='example':
        from .project import save_project
        save_project(new_wave_project(args.kind,device=args.device,rms_waves=args.rms_waves,axis_deg=args.axis_deg),args.output)
    else:
        data=json.dumps(read_wave_plane(args.run,args.index,samples=args.samples),indent=2,allow_nan=False)+'\n'
        if args.output:
            with args.output.open('x') as out:out.write(data)
        else:print(data,end='')
    return 0

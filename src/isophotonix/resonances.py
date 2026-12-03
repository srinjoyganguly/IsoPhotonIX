"""Measure optical power peaks/dips and inspect source sampling and linewidth eligibility."""
from ._resources import activate_backend
activate_backend()
from backend.resonance import inspect_spectrum, normalize_spectrum
from backend.resonance_io import inspection_bundle, modal_spectrum, recorded_catalog, recorded_spectrum

__all__ = ['inspect_spectrum','normalize_spectrum','inspection_bundle','modal_spectrum','recorded_catalog','recorded_spectrum']


def add_cli(commands):
    from pathlib import Path
    group = commands.add_parser('resonances', help='inspect sampled optical power resonance widths and confidence')
    actions = group.add_subparsers(dest='operation', required=True)
    actions.add_parser('list', help='list bundled native ring measurements')
    ring = actions.add_parser('recorded', help='extract a registered measured ring power spectrum')
    ring.add_argument('case')
    ring.add_argument('--channel', default='drop')
    native = actions.add_parser('modal', help='extract the modal power of a certified two-port run')
    native.add_argument('directory', type=Path)
    native.add_argument('--channel', choices=('S11','S21','S12','S22'), default='S21')
    for command in (ring,native):
        command.add_argument('-o','--output', type=Path)
    for op in ('inspect','export'):
        sub = actions.add_parser(op, help='measure this spectrum' if op=='inspect' else 'bundle standalone Python and a notebook')
        sub.add_argument('spectrum', type=Path)
        sub.add_argument('--kind', choices=('peak','dip'), default='peak')
        sub.add_argument('-o','--output', type=Path, required=op=='export')


def run_cli(args):
    import json
    from backend.project import MAX_PROJECT_BYTES, parse_json
    if args.operation == 'list':
        value = recorded_catalog()
    elif args.operation == 'recorded':
        value = recorded_spectrum(args.case, args.channel)
    elif args.operation == 'modal':
        value = modal_spectrum(args.directory, args.channel)
    else:
        with args.spectrum.open('rb') as source:
            data = parse_json(source.read(MAX_PROJECT_BYTES+1))
        if args.operation == 'export':
            bundle = inspection_bundle(data, args.kind)
            with args.output.open('xb') as out:
                out.write(bundle)
            return 0
        value = inspect_spectrum(data, args.kind)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    output = getattr(args, 'output', None)
    if output:
        with output.open('x', encoding='utf-8') as out:
            out.write(text)
    else:
        print(text, end='')
    return 0

"""Local multiport circuit assembly, physically placed reference planes and optical interchange."""
import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from .calibrated_network import reduce_hierarchy
from .evidence import recorded_json
from .optical_touchstone import export_touchstone, import_touchstone
from .project_api import read_document
from .port_sampling import port_sampling

router = APIRouter(prefix='/api/hierarchy')
ROOT = Path(__file__).resolve().parents[1]


@router.get('/example')
def example():
    folder = ROOT / 'examples/hierarchical-coupler'
    def read(name):
        return json.loads((folder / (name+'.json')).read_bytes())
    try:
        benchmark=recorded_json(ROOT/'docs/verification/hierarchical-four-port.json.gz', 41861,
                                'ad6da5a79589b9738dfa2148bff0b232a10ecfb35742ecbdb1d19cdf0e3e8e1f')
    except ValueError as exc:
        raise HTTPException(503, 'The registered four-port reference is unavailable.') from exc
    return dict(schema='isophotonix-hierarchy-workspace-v1',network=read('network-r16'),
                placements=read('placements'),schematic=read('schematic'),
                mask_base64=base64.b64encode((folder/'design.gds').read_bytes()).decode('ascii'),
                swapped_schematic=read('swapped-schematic'),
                benchmark=benchmark)


@router.get('/port-grid')
def transverse_port_grid(resolution: float, width_um: float, height_um: float):
    try:
        return port_sampling(resolution, [width_um,height_um])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get('/example/terminal-phase')
def terminal_phase():
    from .circuit_lead_evidence import terminal_measurement
    return terminal_measurement()


@router.get('/example/travelling-phase')
def travelling_phase():
    from .circuit_lead_evidence import measurement
    return measurement()


@router.get('/example/travelling-phase.zip')
def travelling_phase_code():
    from .circuit_lead_evidence import bundle
    return Response(bundle(),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="guide-phase.zip"'})


@router.get('/example/lead-modes')
def reference_lead_modes():
    return json.loads((ROOT/'docs/verification/hierarchy-port-dispersion.json').read_bytes())


@router.get('/example/field')
def example_field():
    from .dataset_catalog import historical_report_bytes
    return json.loads(historical_report_bytes(ROOT/'docs/verification/hierarchical-mask-plane.json'))


@router.get('/example/fdtdx')
def independent_gpu(archive: bool=False, resolution: int=16):
    from .hierarchy_gpu_evidence import replay_bundle, verified_result
    if resolution not in (16,20):
        raise HTTPException(422,'Available independent GPU resolutions are 16 and 20.')
    try:
        if archive:
            return Response(replay_bundle(ROOT,resolution),media_type='application/zip',
                headers={'Content-Disposition': 'attachment; filename="four-port-fdtdx.zip"' if resolution==16 else
                         'attachment; filename="four-port-fdtdx-r20.zip"'})
        return verified_result(ROOT,resolution)
    except FileNotFoundError as exc:
        raise HTTPException(404,'Measured independent GPU evidence is unavailable in this build.') from exc
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(409,'The saved GPU sources or measured arrays are inconsistent.') from exc


@router.get('/example/fullwave')
def fullwave():
    from .hierarchy_export import fullwave_example
    return Response(fullwave_example(),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="four-port-meep.zip"'})


def evaluate(action, data):
    if action == 'import-touchstone':
        if set(data) != {'text','basis'} or not isinstance(data['text'],str):
            raise ValueError('Supply an ASCII Touchstone 2.0 file and its optical basis sidecar.')
        return import_touchstone(data['text'].encode('ascii'),data['basis'])
    if action == 'export':
        from .gds_api import decode_native_mask
        from .hierarchy_export import bundle
        if set(data) != {'network','placements','mask_base64','schematic'} or not isinstance(data['schematic'],dict):
            raise ValueError('Supply the measured network, physical origins, native mask and connectivity schematic.')
        output = bundle(data['network'],data['placements'],
                        mask=decode_native_mask(data['mask_base64']),schematic=data['schematic'])
        return Response(output,media_type='application/zip',
                        headers={'Content-Disposition':'attachment; filename="hierarchical-circuit.zip"'})
    if set(data) != {'network','placements'}:
        raise ValueError('Supply the measured circuit and physical x origin of each child in µm.')
    model = reduce_hierarchy(data['network'],data['placements'])
    if action == 'reduce':
        return model
    content, basis = export_touchstone(model)
    out = BytesIO()
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        z.writestr(f"circuit.s{len(model['ports'])}p",content)
        z.writestr('optical-basis.json',json.dumps(basis,indent=2,allow_nan=False)+'\n')
    return Response(out.getvalue(),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="optical-touchstone.zip"'})


@router.post('/{action}')
async def compute(action:str, request: Request):
    if action not in ('reduce','touchstone','import-touchstone','export'):
        raise HTTPException(404,'Unknown hierarchical circuit operation.')
    data = await read_document(request,'Hierarchical circuit',max_bytes=(12 if action=='export' else 4)*1024*1024)
    try:
        return await run_in_threadpool(evaluate,action,data)
    except (ValueError,KeyError,TypeError,OverflowError) as error:
        raise HTTPException(422,str(error)) from error

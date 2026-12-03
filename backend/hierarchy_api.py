"""Local multiport circuit assembly, physically placed reference planes and optical interchange."""
import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from .calibrated_network import reduce_hierarchy
from .optical_touchstone import export_touchstone, import_touchstone
from .project_api import read_document

router = APIRouter(prefix='/api/hierarchy')
ROOT = Path(__file__).resolve().parents[1]


@router.get('/example')
def example():
    folder = ROOT / 'examples/hierarchical-coupler'
    def read(name):
        return json.loads((folder / (name+'.json')).read_bytes())
    return dict(schema='isophotonix-hierarchy-workspace-v1',network=read('network-r16'),
                placements=read('placements'),schematic=read('schematic'),
                mask_base64=base64.b64encode((folder/'design.gds').read_bytes()).decode('ascii'),
                swapped_schematic=read('swapped-schematic'),
                benchmark=json.loads((ROOT/'docs/verification/hierarchical-four-port.json').read_bytes()))


def evaluate(action, data):
    if action == 'import-touchstone':
        if set(data) != {'text','basis'} or not isinstance(data['text'],str):
            raise ValueError('Supply an ASCII Touchstone 2.0 file and its optical basis sidecar.')
        return import_touchstone(data['text'].encode('ascii'),data['basis'])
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
    if action not in ('reduce','touchstone','import-touchstone'):
        raise HTTPException(404,'Unknown hierarchical circuit operation.')
    data = await read_document(request,'Hierarchical circuit')
    try:
        return await run_in_threadpool(evaluate,action,data)
    except (ValueError,KeyError,TypeError,OverflowError) as error:
        raise HTTPException(422,str(error)) from error

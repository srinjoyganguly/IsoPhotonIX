"""Local GDS JSON endpoints; uploaded names never select server paths."""
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from .gds_worker import MAX_JSON,dispatch
from .process_stack import suggest_process,validate_process
from .project import parse_json

router=APIRouter(prefix='/api/gds')


def decode_native_mask(encoded):
    import base64
    if not isinstance(encoded,str):
        raise ValueError('Supply a base64-encoded native mask.')
    raw=base64.b64decode(encoded,validate=True)
    if len(raw)>4*1024*1024 or not raw.startswith((b'%SEMI-OASIS',bytes.fromhex('00060002'))):
        raise ValueError('Choose a native GDSII or OASIS mask up to 4 MiB.')
    return raw


@router.post('/{action}')
async def exchange(action:str,request:Request):
    if action not in ('stack','validate','import','export','drc','drc-bundle','lvs','ebeam-drc','ebeam-bundle','import-oasis','export-oasis'):
        raise HTTPException(404,'Unknown GDS action.')
    if request.headers.get('content-type','').partition(';')[0].strip().lower()!='application/json':
        raise HTTPException(415,'Send an application/json GDS request.')
    body=bytearray()
    async for chunk in request.stream():
        if len(body)+len(chunk)>MAX_JSON:raise HTTPException(413,'GDS request exceeds 12 MiB.')
        body.extend(chunk)
    try:
        payload=parse_json(body,max_bytes=MAX_JSON)
        if not isinstance(payload,dict):raise ValueError('GDS request must be an object.')
        if action in ('ebeam-drc','ebeam-bundle'):
            from pathlib import Path
            from .public_mask_rules import check
            from .public_mask_export import bundle
            if set(payload) not in ({'example','top_cell'},{'mask_base64','top_cell'}):
                raise ValueError('Choose the bundled EBeam mask or provide native mask bytes and a top cell.')
            if 'example' in payload:
                if payload['example']!='ebeam-controls':
                    raise ValueError('Unknown public EBeam example.')
                raw=(Path(__file__).resolve().parents[1]/'examples/ebeam-public/controls.gds').read_bytes()
            else:
                raw=decode_native_mask(payload['mask_base64'])
            result=await run_in_threadpool(check,raw,payload['top_cell'])
            if action=='ebeam-drc':return result
            data=await run_in_threadpool(bundle,raw,result)
            return Response(data,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="public-ebeam-mask.zip"'})
        if action=='lvs':
            if set(payload)!={'mask_base64','schematic'}:
                raise ValueError('Supply a GDSII or OASIS mask and its abutment schematic.')
            raw=decode_native_mask(payload['mask_base64'])
            native='lvs-oasis' if raw.startswith(b'%SEMI-OASIS') else 'lvs'
            return await run_in_threadpool(dispatch,native,payload)
        if action=='validate':
            if set(payload)!={'process'}:raise ValueError('Supply one process document.')
            return await run_in_threadpool(validate_process,payload['process'])
        if action=='stack':return await run_in_threadpool(suggest_process,**payload)
        if action=='drc-bundle':
            from .mask_drc import reproduction_bundle
            report=await run_in_threadpool(dispatch,'drc',payload)
            data=await run_in_threadpool(reproduction_bundle,payload,report)
            return Response(data,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="mask-drc.zip"'})
        return await run_in_threadpool(dispatch,action,payload)
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        raise HTTPException(422,str(exc)) from exc

"""Local GDS JSON endpoints; uploaded names never select server paths."""
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from .gds_worker import MAX_JSON,dispatch
from .process_stack import suggest_process,validate_process
from .project import parse_json

router=APIRouter(prefix='/api/gds')


@router.post('/{action}')
async def exchange(action:str,request:Request):
    if action not in ('stack','validate','import','export','drc','drc-bundle','import-oasis','export-oasis'):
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

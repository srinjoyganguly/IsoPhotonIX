"""Local finite etched-profile authoring. Building a project does not launch a solver."""
from fastapi import APIRouter,HTTPException,Request
from .etch_profile import example_profile, prepare_profile, measured_die_corner
from .project_api import validation_error
from .project import parse_json

router=APIRouter(prefix='/api/fabrication/etch-profile')
BODY_LIMIT=6*1024**2


@router.get('/example')
def example():
    return example_profile()


@router.get('/measured/{die}')
def measured(die:str):
    try:
        recipe,record=measured_die_corner(die)
        return {'recipe':recipe,'measurement':record}
    except ValueError as exc:
        raise validation_error(exc) from exc


@router.post('')
async def design(request:Request):
    if request.headers.get('content-type','').partition(';')[0].strip().lower()!='application/json':
        raise HTTPException(415,'Send the etched-profile design as application/json.')
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>BODY_LIMIT:raise HTTPException(413,'The etched-profile upload exceeds 6 MiB.')
        raw.extend(chunk)
    from fastapi.concurrency import run_in_threadpool
    try:return await run_in_threadpool(prepare_profile,parse_json(raw,max_bytes=BODY_LIMIT))
    except (ValueError,TypeError,KeyError,RuntimeError) as exc:raise validation_error(exc) from exc

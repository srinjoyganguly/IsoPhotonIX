"""Local project file endpoints. Opening or saving a project starts no worker."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from .study_recommendation import Quantity, recommend
from .project import MAX_PROJECT_BYTES, NewProjectRequest, new_project, normalize_project, parse_json

router = APIRouter(prefix='/api/projects')


async def read_document(request: Request, kind: str, *, max_bytes=MAX_PROJECT_BYTES):
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, f'Send an application/json {kind.lower()} document.')
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise HTTPException(413, f'{kind} JSON exceeds {max_bytes//(1024*1024)} MiB.')
        body.extend(chunk)
    try:
        return await run_in_threadpool(parse_json, body, max_bytes=max_bytes)
    except ValueError as exc:
        raise HTTPException(422, f'Invalid {kind.lower()} JSON: ' + str(exc)) from exc


async def document(request: Request):
    return await read_document(request, 'Project')


def validation_error(exc):
    if isinstance(exc, ValidationError):
        return HTTPException(422, exc.errors(include_context=False, include_input=False, include_url=False))
    return HTTPException(422, str(exc))


def opened(value=Depends(document)):
    try:
        return normalize_project(value)
    except (ValueError, TypeError, KeyError) as exc:
        raise validation_error(exc) from exc


@router.post('/new')
def create(value=Depends(document)):
    try:
        request = NewProjectRequest.model_validate(value)
        return new_project(request.name, request.geometry).model_dump()
    except (ValueError, KeyError, TypeError) as exc:
        raise validation_error(exc) from exc


@router.post('/validate')
def validate(project=Depends(opened)):
    return project.model_dump()


@router.post('/recommend')
def measurement_models(quantity: Quantity, project=Depends(opened)):
    return recommend(project, quantity)


def compiled(study_id: str, project=Depends(opened)):
    try:
        return project.compile(study_id)
    except (ValueError, KeyError, TypeError) as exc:
        raise validation_error(exc) from exc


@router.post('/{study_id}/config')
def config(study=Depends(compiled)):
    return study.model_dump()

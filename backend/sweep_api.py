"""Local HTTP endpoints for parameter sweeps. Every variant is compiled before queue admission."""
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from . import project_api
from .parameter_sweep import preview, sweep_plan
from .project import normalize_project, snapshot
from .sweep_results import UnknownSweep, records, result


def sweep_router(manager, submit, archive_response):
    router = APIRouter()

    def validated(study_id, document):
        try:
            return sweep_plan(document, study_id)
        except (KeyError, TypeError, ValueError) as error:
            raise project_api.validation_error(error) from error

    @router.post('/api/projects/{study_id}/sweep/plan')
    def plan(study_id: str, document=Depends(project_api.document)):
        return preview(validated(study_id, document))

    @router.post('/api/projects/{study_id}/sweep/queue', status_code=202)
    def queue(study_id: str, request_id: UUID, document=Depends(project_api.document)):
        registered = validated(study_id, document)
        reply = {'request_id': str(request_id), 'plan_sha256': registered['plan_sha256'],
                 'jobs': [], 'fully_submitted': False, 'error': None}
        for case in registered['cases']:
            variant = normalize_project(case['project'])
            ticket = {key: case[key] for key in ('index', 'coordinates', 'config_sha256', 'project_sha256')}
            ticket.update(request_id=str(request_id), plan_sha256=registered['plan_sha256'],
                          axes=registered['axes'], sampling=registered['sampling'], count=len(registered['cases']))
            try:
                job = submit(variant.compile(study_id), snapshot(variant, study_id),
                             queue_options=('normal', [], case['estimate']), sweep_request=ticket)
            except HTTPException as error:
                if not reply['jobs']:
                    raise
                reply['error'] = error.detail
                return reply
            reply['jobs'].append({'index': case['index'], 'job_id': job['id'], 'status': job['status']})
        reply['fully_submitted'] = True
        return reply

    @router.get('/api/analysis/project-sweeps/{request_id}')
    def report(request_id: UUID, direction: Literal['t','r']='t', order: int=Query(0,ge=-63,le=63),
               parameter: Literal['S11','S21','S12','S22']='S21'):
        try:
            return result(manager, request_id, direction, order, parameter)
        except UnknownSweep as error:
            raise HTTPException(404, str(error)) from error
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(409, str(error)) from error

    @router.get('/api/analysis/project-sweeps/{request_id}/objective')
    def objective(request_id: UUID, direction: Literal['t','r']='t', order: int=Query(0,ge=-63,le=63),
                  parameter: Literal['S11','S21','S12','S22']='S21',
                  objective: Literal['maximize-minimum','minimize-maximum']='maximize-minimum',
                  threshold: float=Query(.25,ge=0,allow_inf_nan=False)):
        from .design_objectives import analyze
        measured=report(request_id,direction,order,parameter)
        try:
            return analyze(measured,objective,threshold)
        except ValueError as error:
            raise HTTPException(422,str(error)) from error

    @router.get('/api/analysis/project-sweeps/{request_id}/reproduce')
    def reproduce(request_id: UUID):
        from .sweep_export import sweep_archive
        try:
            rows = records(manager, request_id)
            if len(rows) != rows[0][1]['count'] or any(j['status'] != 'completed' for j, _ in rows):
                raise ValueError('All physical cases must complete before exporting a measured sweep.')
            return archive_response(lambda target: sweep_archive(manager.directory, rows, target),
                                    f'isophotonix-sweep-{request_id}-python-notebook.zip', kind='builds')
        except UnknownSweep as error:
            raise HTTPException(404, str(error)) from error
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(409, str(error)) from error
    return router

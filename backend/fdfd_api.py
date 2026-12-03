"""Create and review explicitly selected CPU frequency-domain checks for physical periodic projects."""
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from .fdfd_project import add_fdfd_study
from .project_api import document, validation_error


class FromPeriodic(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid')
    project:dict
    study_id:str=Field(min_length=1,max_length=64)
    cells_per_period:int=Field(ge=32,le=192)
    target:Literal['fdfd/cpu']


def router(completed,capabilities):
    panel=APIRouter()
    @panel.get('/api/periodic/fdfd/target')
    def target(refresh:bool=False):
        return capabilities(refresh=refresh,target=('fdfd','cpu'))['targets'][0]
    @panel.post('/api/periodic/fdfd/project')
    def project(value=Depends(document)):
        try:
            req=FromPeriodic.model_validate(value)
            return add_fdfd_study(req.project,req.study_id,req.cells_per_period,req.target).model_dump()
        except (ValueError,TypeError,KeyError) as exc:
            raise validation_error(exc) from exc
    @panel.get('/api/jobs/{job_id}/fdfd')
    def result(job_id:str):
        from .fdfd_results import response
        job,folder=completed(job_id)
        if job['config'].get('study_type')!='periodic-fdfd':
            raise HTTPException(422,'Choose a completed finite-difference diffraction study.')
        try:
            return response(folder,job['config'])
        except (OSError,ValueError,TypeError,KeyError) as exc:
            raise HTTPException(409,'Stored frequency-domain fields do not pass the native checks.') from exc
    @panel.get('/api/analysis/diffraction-pair')
    def paired(fourier_id:str=Query(pattern='^[0-9a-f]{32}$'),fdfd_id:str=Query(pattern='^[0-9a-f]{32}$')):
        from .diffraction_pair import IncompatiblePair, compare_saved
        fourier,first=completed(fourier_id)
        finite,second=completed(fdfd_id)
        try:
            return compare_saved(first,second,fourier_config=fourier['config'],fdfd_config=finite['config'])
        except IncompatiblePair as exc:
            raise HTTPException(422,str(exc)) from exc
        except (OSError,ValueError,TypeError,KeyError) as exc:
            raise HTTPException(409,'A stored diffraction result failed its native data checks.') from exc

    return panel

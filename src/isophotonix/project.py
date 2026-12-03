"""Offline project API. Works without running a server or loading a solver."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._resources import activate_backend

activate_backend()
from backend.project import MAX_PROJECT_BYTES, Project, canonical_bytes, new_project, normalize_project, read_project

__all__ = ['Project', 'new_project', 'normalize_project', 'read_project', 'save_project', 'recommend_studies']


def recommend_studies(project, quantity):
    """Check saved studies and candidate observables against the editable scene without running a solver."""
    from backend.study_recommendation import recommend
    canonical = normalize_project(project.model_dump() if isinstance(project, Project) else project)
    return recommend(canonical, quantity)


def save_project(project, path, *, overwrite=False):
    """Validate and atomically save editable state. Default is create-only."""
    data = project.model_dump() if isinstance(project, Project) else project
    validated = normalize_project(data)
    payload = json.dumps(validated.model_dump(), ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8') + b'\n'
    if len(payload) > MAX_PROJECT_BYTES:
        payload = canonical_bytes(validated.model_dump())
    target = Path(path)
    stream = NamedTemporaryFile(dir=target.parent, prefix='.isophotonix-', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target

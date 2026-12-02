# Portable IsoPhotonIX projects

An IsoPhotonIX project stores one editable 3D scene and a list of named finite-layout field studies. Each study stores its source position, wavelength, cladding, mesh, duration, absorbing boundary and selected solver/device. Geometry is stored once. Moving a component changes the physical input for every subsequent field study in this project. Completed runs retain their original geometry and execution settings.

## Create, import and run

Use a new output filename for each CLI create/import operation. The CLI refuses to overwrite an existing design.

```bash
isophotonix project new --name "Coupler" -o coupler.isophotonix.json
isophotonix project import layout-config.json -o migrated.isophotonix.json
isophotonix project validate migrated.isophotonix.json
isophotonix run migrated.isophotonix.json --study field-1 --output my-field-run
```

The new command creates a blank scene. An imported finite-layout configuration includes one study named `field-1`. Importing an earlier geometry draft preserves its objects, material assignments, component IDs, port connections and geometry schema, with an empty studies list. Repeating an import of the same normalized input gives the same project ID. Other historical study types remain available through their original standalone execution and export commands. A file containing multiple studies requires an explicit study ID for execution.

## Editable file and execution snapshot

Version 1 has the top-level fields `schema` (`isophotonix-project`), `schema_version` (integer 1), `id`, `name`, `geometry` and `studies`. Each study has an `id`, a `name` and a `settings` object. The settings follow the finite-layout `layout-3d` schema version 6 with the geometry supplied by the project. Lengths are in µm, duration is in fs, and positions use the geometry's Cartesian x/y/z axes. The project reader accepts at most 4 MiB of JSON and 64 uniquely identified studies. Duplicate JSON keys, non-finite numbers, unsupported versions and unknown fields fail validation. Project documents contain data only.

IsoPhotonIX allows structural validation and saving of an unfinished design. Compiling a study checks the current physical geometry, source, grid and simulation budget. The job submit route checks the explicitly selected target. Meep uses CPU. FDTDX supports a configured CPU or NVIDIA GPU. Future material, fabrication and circuit studies require their own physical models.

## Local Python API

```python
from isophotonix.project import read_project, save_project

project = read_project("migrated.isophotonix.json")
project.name = "Coupler mesh study"
config = project.compile("field-1").model_dump()
print(config["solver"], config["device"], config["source_um"])
save_project(project, "coupler-study.isophotonix.json")
```

Opening and compiling use the Python controller offline. Launching a study requires the corresponding local solver environment. To update an existing file atomically from Python, pass `overwrite=True` to `save_project`. The default creates a new file exclusively.

## Local HTTP API

Send JSON with `Content-Type: application/json`. The path study ID selects one study in the posted document.

| POST route | Request | Response |
| --- | --- | --- |
| `/api/projects/new` | Object with `name` and optional `geometry` | New version-1 project |
| `/api/projects/validate` | Project, earlier scene or finite-layout configuration | Normalized project |
| `/api/projects/{study_id}/config` | Project | Validated execution configuration |
| `/api/projects/{study_id}/export` | Project | Offline project, study configuration, Python and notebook ZIP |
| `/api/projects/{study_id}/jobs` | Project | Existing local job protocol, including the selected study and project digest |

Use `GET /api/projects/{project_id}/jobs` for this project’s runs, sorted newest first. Supply `limit` (1–100) and `offset` to page through summaries. Fetch the existing individual job URL to inspect its full configuration, fields and result passport.

CLI project runs and API job submissions write the exact normalized project to `project.json` in the run directory alongside `config.json`. The CLI writes `project-origin.json`. API jobs record project ID, selected study ID and project SHA-256 in the job record and passport. The result ZIP includes the saved project. Reproduction exports include the portable `project.json`, standalone `study.py`, notebook and frozen physical configuration. The project digest identifies the submitted document, including its name and companion studies. Scientific accuracy requires separate numerical checks.

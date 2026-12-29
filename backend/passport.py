"""Inspectable run records and stored-frame access, without recomputing physics."""
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from html import escape
import json
import os
from pathlib import Path

import numpy as np


class FramesUnavailable(LookupError):
    pass


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return {"name": path.name, "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _project_file(output, identity, config):
    """Check the saved scene and compile the selected study exactly as at submission."""
    project_file = file_record(output / 'project.json')
    if project_file['sha256'] != identity['sha256']:
        raise ValueError('Saved project differs from the project at submission.')
    from .project import read_project
    document = read_project(output / 'project.json')
    selected = next((study for study in document.studies if study.id == identity['study_id']), None)
    if document.id != identity['id'] or document.name != identity['name'] or selected is None:
        raise ValueError('Saved project identity or study selection differs from the run record.')
    compiled=document.compile(selected.id).model_dump()
    if compiled!=config:
        from .periodic_project import matches_historical_box_stack
        if (compiled.get('study_type') not in ('periodic-te','periodic-tm') or
                not matches_historical_box_stack(document.geometry,selected.settings,compiled,config)):
            raise ValueError('Saved project study differs from the executed physical configuration.')
    return project_file


@lru_cache(maxsize=2)
def _stored_frames(filename, modified_ns, size):
    # NPZ members are compressed: cache two immutable frame arrays so scrubbing
    # does not repeatedly decompress every saved frame on each request.
    del modified_ns, size
    with np.load(filename, allow_pickle=False) as arrays:
        if "frames" not in arrays or "times_fs" not in arrays:
            raise FramesUnavailable("This run did not record time frames; its final snapshot remains available.")
        frames, times = arrays["frames"], arrays["times_fs"]
        shape = arrays["field"].shape
    if frames.ndim != 3 or frames.shape[1:] != shape or times.ndim != 1 or len(times) != len(frames):
        raise ValueError("Stored frame dimensions or times are inconsistent with the final field.")
    if not len(frames):
        raise FramesUnavailable("This run has no recorded time frames.")
    if not np.isfinite(frames).all() or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Stored frames or recorded times contain invalid values.")
    frames.setflags(write=False)
    times.setflags(write=False)
    return frames, times, float(np.max(np.abs(frames)))


def stored_frames(output):
    path = Path(output) / "arrays.npz"
    stat = path.stat()
    return _stored_frames(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def _vector_mirror_record(config,metadata,arrays):
    sector=config.get("mirror_sector")
    native=[(wave["wavelength_um"],side,i,mode.get("transverse_mirror"))
            for wave in metadata["wavelengths"] for side,group in enumerate(wave["modes"])
            for i,mode in enumerate(group)]
    if sector is None:
        if any(control is not None for _,_,_,control in native):
            raise ValueError("A stored mirror reduction has no matching original project setting.")
        return {}
    signs={"even":1,"odd":-1}
    sy,sz=(signs[item] for item in sector.split("-"))
    ny,nz=arrays["E"].shape[-2:]
    controls=[]
    for wavelength,side,mode,control in native:
        if (not control or control["sector"]!=sector or control["full_unknowns"]!=2*ny*nz or
            not 0<control["solved_unknowns"]<control["full_unknowns"] or
            not 0<=control["full_operator_invariance_error"]<=1e-10):
            raise ValueError("A native mirror field disagrees with its full-domain Maxwell reduction.")
        controls.append(dict(wavelength_um=wavelength,section=side+1,mode=mode+1,**control))
    maximum=0.
    # Each field component has its own Yee-grid sites and polar/axial mirror sign.
    for family,staggered,signatures in (("E",((1,0),(0,1)),((-sy,sz),(sy,-sz))),
                                         ("H",((0,1),(1,0)),((sy,-sz),(-sy,sz)))):
        for i,(offset,parity) in enumerate(zip(staggered,signatures)):
            native_field=arrays[family][:,:,i+1]
            for axis in (0,1):
                n=native_field.shape[-2+axis]
                flip=np.take(native_field,(-np.arange(n)-offset[axis])%n,axis=-2+axis)
                # Normalize each residual by the whole transverse field, including near-zero components.
                numerator=np.linalg.norm((native_field-parity[axis]*flip).reshape(*native_field.shape[:2],-1),axis=-1)
                tangent=arrays[family][:,:,1:].reshape(*native_field.shape[:2],-1)
                maximum=max(maximum,float(np.max(numerator/np.linalg.norm(tangent,axis=-1))))
    if maximum>1e-7:
        raise ValueError("Stored native electric or magnetic arrays violate their declared transverse mirror sector.")
    return dict(transverse_mirror_sector=sector,mirror_operator_controls=controls,
                maximum_stored_EH_parity_residual=maximum)


def _vector_eme_record(config, metadata, arrays):
    """Build physical-channel checks and phase references from retained native arrays."""
    ports = config['mode_count']
    total = ports + config.get('auxiliary_mode_count', 0)
    waves = arrays['wavelength_um']
    nsections = arrays['beta'].shape[1]
    reports = metadata['wavelengths']
    tracking = metadata['tracking']
    if len(reports) != len(waves) or len(tracking) != len(waves):
        raise ValueError('Vector wavelength metadata differs from native fields.')
    all_channels = []
    for index, (wave, report, matched) in enumerate(zip(waves, reports, tracking)):
        modes = report['modes']
        residual = np.asarray(report['native_continuity_residuals'], dtype=float)
        if nsections == 1 and residual.size == 0:
            residual = residual.reshape(0, 2*ports)
        if (report['wavelength_um'] != wave or residual.shape != (nsections-1, 2*ports) or
                not np.isfinite(residual).all() or np.any(residual < 0) or len(modes) != nsections or
                any(len(group) != total for group in modes)):
            raise ValueError('Invalid full-vector interface or section status.')
        if len(matched) != (nsections if index else 0):
            raise ValueError('Missing full-vector wavelength tracking records.')
        for section in matched:
            if len(section['ambiguous']) != total:
                raise ValueError('Invalid full-vector tracking status.')
        eigen = [item['residual'] for group in modes for item in group]
        absorber = [item['pml_intensity_fraction'] for group in modes for item in group]
        if (not np.isfinite(eigen).all() or min(eigen) < 0 or not np.isfinite(absorber).all() or
                min(absorber) < 0 or max(absorber) > 1+1e-9):
            raise ValueError('Invalid full-vector mode residual or absorber fraction.')
        inputs = []
        for channel in range(2*ports):
            mode = channel % ports
            right = channel >= ports
            opposite = channel-ports if right else channel+ports
            reflected, transmitted = arrays['power_rt'][index,channel]
            interface = residual[:,channel]
            checks = {
                'field_continuity': bool(np.all(interface <= .10)),
                'passive_ports': bool(min(reflected, transmitted) >= -1e-8 and 1-reflected-transmitted >= -.02),
                'mode_identity': all(not section['ambiguous'][mode] for section in matched),
            }
            def coefficient(row):
                value = arrays['S'][index,row,channel]
                return {'real':float(value.real), 'imag':float(value.imag)}
            inputs.append({
                'input_index': channel, 'side': 'right' if right else 'left', 'mode_number': mode+1,
                'interface_residuals': interface.tolist(), 'checks': checks,
                'incident_terminal_pml_intensity_fraction': modes[-1 if right else 0][mode]['pml_intensity_fraction'],
                'total_reflected_power': float(reflected), 'total_transmitted_power': float(transmitted),
                'same_mode_r': coefficient(channel), 'same_mode_t': coefficient(opposite),
            })
        gates = dict(eigen_residual=max(eigen)<=1e-7,pml_energy=max(absorber)<=.005)
        gates.update({key:all(item['checks'][key] for item in inputs) for key in ('field_continuity','passive_ports','mode_identity')})
        if gates != report['gates'] or bool(report['pass_all']) != all(gates.values()):
            raise ValueError('Recorded full-vector gate disagrees with native per-input data.')
        all_channels.append({'wavelength_um':float(wave),'native_checks':gates,'inputs':inputs})
    if bool(metadata['qualified']) != all(all(item['native_checks'].values()) for item in all_channels):
        raise ValueError('Recorded full-vector overall status disagrees with its wavelengths.')
    return {
        **_vector_mirror_record(config,metadata,arrays),
        'field_wavelength_um':float(waves[config['field_wavelength_index']]),
        'native_arrays':{name:{'shape':list(values.shape),'dtype':str(values.dtype)} for name,values in arrays.items()},
        'array_axes':{'E,H':'section, retained mode, (x,y,z) component, y, z at field wavelength',
                      'S':'wavelength, outgoing physical channel, incoming physical channel',
                      'beta':'wavelength, section, retained mode (radians per micrometre)',
                      'forward_left,backward_right':'section, retained mode, physical input at field wavelength',
                      'power_rt':'wavelength, physical input, (reflection,transmission)'},
        'phase_convention':metadata['field_reference'], 'power_convention':metadata['terminal_power'],
        'wavelength_status':all_channels,
    }


def build_passport(job, output):
    output = Path(output)
    from .archive_io import native_result_names, open_artifact
    inspected = native_result_names(job['config']) | {'metadata.json', 'config.json', 'implementation.zip'}
    if 'project' in job:
        inspected.add('project.json')
    for name in inspected:
        if os.path.lexists(output/name):
            with open_artifact(output/name):
                pass
    config = json.loads((output / "config.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    new_vector_types = {'vector-periodic-cell', 'vector-eme'}
    isvectorcell = config.get('study_type') == 'vector-periodic-cell'
    isvectoreme = config.get('study_type') == 'vector-eme'
    isfdfd = config.get('study_type')=='periodic-fdfd'
    isstatic = config.get('study_type') == 'electrostatic-capacitance'
    iswave=config.get('study_type')=='scalar-angular-spectrum'
    iseme=config.get('study_type')=='planar-eme'
    isbeamz=config.get('study_type')=='beamz-planar'
    isstrip=config.get('study_type')=='strip-vector-modes'
    ismode=config.get('study_type')=='slab-modes'
    isperiodic=config.get('study_type') in ('periodic-te','periodic-tm')
    iscavity=config.get('study_type')=='dbr-cavity-1d'
    isfilm=config.get('study_type')=='causal-film-1d'
    ismodal = config.get('study_type') in ('waveguide-ports-3d','taper-ports-3d')
    istaper = config.get("study_type") == "taper-3d"
    islayout = config.get("study_type") == "layout-3d"
    is3d = islayout or ismodal or istaper or config.get("study_type") == "waveguide-3d"
    isports = config.get("study_type") == "waveguide-ports-2d"
    snapshot_ok = metadata.get("config") == config and job["config"] == config
    if (config.get('study_type') in new_vector_types or job['config'].get('study_type') in new_vector_types or isstrip or job['config'].get('study_type')=='strip-vector-modes' or isfdfd or job['config'].get('study_type')=='periodic-fdfd' or isstatic or job['config'].get('study_type') == 'electrostatic-capacitance' or iswave or job['config'].get('study_type')=='scalar-angular-spectrum' or iseme or job['config'].get('study_type')=='planar-eme' or isbeamz or job['config'].get('study_type')=='beamz-planar' or ismode or job['config'].get('study_type')=='slab-modes' or iscavity or job['config'].get('study_type')=='dbr-cavity-1d' or isperiodic or job['config'].get('study_type') in ('periodic-te','periodic-tm') or isfilm or job['config'].get('study_type')=='causal-film-1d' or islayout or isports or ismodal or istaper or job["config"].get("study_type") in ("waveguide-ports-2d","waveguide-ports-3d","taper-3d","layout-3d","taper-ports-3d")) and not snapshot_ok:
        raise ValueError("Result configuration differs between saved files and the run snapshot.")
    if isvectorcell:
        from .vector_cell_results import read_arrays
        vector_data = read_arrays(output, metadata)
        component = 'Ex,Ey'
        field = vector_data['transmitted_e_x']
        finite, shape_ok, nonzero, frame_count = True, True, bool(np.any(field)), 0
        coordinate_detail = f"{len(vector_data['x_um'])} x and {len(vector_data['y_um'])} y samples"
    elif isvectoreme:
        from .vector_eme_results import read_arrays
        from .vector_eme_geometry import vector_spec
        sections = vector_spec(config)['sections']
        expected_planes = [sections[0]['x0'], sections[-1]['x1']]
        if metadata.get('reference_planes_x_um') != expected_planes:
            raise ValueError('Recorded phase reference planes differ from the physical vector EME section faces.')
        if job.get('result') is not None and metadata != job['result']:
            raise ValueError('Vector EME metadata differs from the completed job record.')
        vector_data = read_arrays(output, config, metadata)
        component = 'E,H'
        field = vector_data['E']
        finite, shape_ok, nonzero, frame_count = True, True, bool(np.any(field)), 0
        coordinate_detail = f"{field.shape[-2]} transverse y and {field.shape[-1]} z samples"
    elif isfdfd:
        from .fdfd_results import read_arrays
        diffraction=read_arrays(output,config,metadata)
        fields=diffraction['grid_field'][diffraction['valid_bin']]
        field=fields[:,1:-1];component='Ey'
        finite,shape_ok,nonzero,frame_count=True,True,bool(np.any(field)),0
        coordinate_detail=f"{len(diffraction['x_um'])} transverse and {len(diffraction['depth_um'])} depth cell centers"
    elif isstatic:
        from .electrostatic_results import read_arrays
        static = read_arrays(output, config, metadata)
        field = static['potential_V']
        component = 'potential'
        finite, shape_ok, nonzero, frame_count = True, True, bool(np.any(field)), 0
        coordinate_detail = f"{len(static['y_um'])} y and {len(static['z_um'])} z cell centres"
    elif iswave:
        from .scalar_wave_results import read_arrays
        wave=read_arrays(output,config,metadata)
        field=wave['field_complex'];component='U';finite=True;shape_ok=True;nonzero=bool(np.any(field))
        frame_count=0;coordinate_detail=f"{field.shape[0]} physical planes on {field.shape[2]} × {field.shape[1]} transverse samples"
    elif iseme:
        from .eme_results import read_arrays
        eme=read_arrays(output,config,metadata)
        component='Ez';field=eme.get('electric_z',np.empty(0));frame_count=0
        finite=True;shape_ok=True;nonzero=bool(np.any(field))
        coordinate_detail=f"{eme['s'].shape[0]} wavelengths, two physical incident directions"
    elif isbeamz:
        from .beamz_planar_results import read_arrays
        planar=read_arrays(output,config,metadata)
        field=planar['device_frames'];component='Ez';finite=True;shape_ok=True;nonzero=bool(np.any(field))
        frame_count=len(field);coordinate_detail=f"{field.shape[2]} × {field.shape[1]} native Ez grid nodes"
    elif isstrip:
        from .strip_mode_results import read_fields
        strip=read_fields(output,config,metadata)
        field=strip['electric'];component='E';finite=True;shape_ok=True;nonzero=bool(np.any(field));frame_count=0
        coordinate_detail=f"{len(strip['y_um'])} × {len(strip['z_um'])} transverse MPB samples"
    elif ismode:
        from .slab_mode_results import read_modes
        modes=read_modes(output,config,metadata)
        mask=modes['computed'];component=metadata['field_component']
        field=modes['electric' if component=='Ez' else 'magnetic'][mask][:,:,2]
        finite=True;shape_ok=True;nonzero=bool(np.any(field));frame_count=0
        coordinate_detail=f"{len(modes['y_um'])} native transverse y samples"
    elif isperiodic:
        from .periodic_results import read_arrays
        spectral=read_arrays(output,config)
        is_tm=config['study_type']=='periodic-tm'
        field=spectral.get('magnetic' if is_tm else 'electric',np.empty((0,0),dtype=complex))
        component='Hy' if is_tm else 'Ey'
        if metadata.get('field_component')!=component:
            raise ValueError('Recorded periodic field component differs from the selected polarization.')
        finite=bool(np.isfinite(field).all()); shape_ok=True
        frame_count=0; nonzero=bool(np.any(field))
        coordinate_detail=f"{field.size} spectral field samples at the selected wavelength"
    elif isfilm or iscavity:
        if iscavity:
            from .dbr_results import validate_dbr_arrays
            film=validate_dbr_arrays(output,config,metadata)
        else:
            from .film_results import validate_arrays
            film=validate_arrays(output,config)
        field=film['field']
        component='Ex';finite=True;shape_ok=True;nonzero=bool(np.any(field));frame_count=0
        coordinate_detail=f"{len(film['z_um'])} physical z samples"
    else:
        component = "Ey" if is3d else "Ez"
        with np.load(output / "arrays.npz", allow_pickle=False) as arrays:
            field, epsilon = arrays["field"], arrays["epsilon"]
            x, y = arrays["x_um"], arrays["y_um"]
            finite = bool(all(np.isfinite(a).all() for a in (field, epsilon, x, y)))
            shape_ok = bool(field.ndim == 2 and epsilon.shape == field.shape and x.ndim == y.ndim == 1
                            and field.shape == (len(y), len(x)))
            if is3d:
                from .volume import validate_volume
                validate_volume(arrays,allow_zero=ismodal,config=config)
                shape_ok = True
                finite = True
            nonzero = bool(np.any(field)) if np.isfinite(field).all() else False
            frame_count = int(len(arrays["frames"])) if "frames" in arrays else 0
            coordinate_detail = f"{len(x)} x and {len(y)} y samples" if not is3d else f"{len(x)} x, {len(y)} y and {len(arrays['z_um'])} z samples"
    files = [file_record(output / name) for name in ("config.json", "metadata.json", "arrays.npz")]
    implementation = metadata.get('implementation_snapshot')
    if implementation is not None:
        from .source_snapshot import FORMAT, FILENAME, read_implementation
        if not isinstance(implementation, dict) or implementation.get('format') != FORMAT or implementation.get('filename') != FILENAME:
            raise ValueError('Unknown saved numerical implementation record.')
        read_implementation(output/FILENAME, implementation.get('sha256'))
        files.append(file_record(output/FILENAME))
    if isports:
        from .spectra import stored_spectrum, spectrum_csv
        spectra = stored_spectrum(output,metadata)
        if (output/'spectrum.csv').read_bytes() != spectrum_csv(spectra).encode():
            raise ValueError('Saved CSV differs from the recorded spectrum.')
        files.extend(file_record(output/name) for name in ('spectra.npz','spectrum.csv'))
        files.extend(file_record(output/name) for name in ('reference-monitors.npz','device-monitors.npz') if (output/name).exists())
    if ismodal:
        from .sparameters import stored_sparameters, sparameters_csv, STAGES
        modal = stored_sparameters(output,metadata)
        if (output/'sparameters.csv').read_bytes() != sparameters_csv(modal).encode():
            raise ValueError('Saved complex CSV differs from the recorded S-matrix.')
        names = ['sparameters.npz','sparameters.csv'] + [f"{stage.replace('_','-')}-monitors.npz" for stage in STAGES]
        if (output/'port-modes.npz').exists():
            names.append('port-modes.npz')
        files.extend(file_record(output/name) for name in names)
    checks = [
        {"label": "Finite numerical values", "passed": finite,
         "detail": f"Final {component}, permittivity, and coordinate arrays contain no NaN or infinite values."},
        {"label": "Nonzero final field", "passed": nonzero,
         "detail": f"At least one final {component} sample is nonzero; this does not establish convergence."},
        {"label": "Matching field and material grids", "passed": shape_ok,
         "detail": f"Field shape {list(field.shape)}; coordinates contain {coordinate_detail}."},
        {"label": "Consistent saved configuration", "passed": snapshot_ok,
         "detail": "Config file, saved worker metadata, and run snapshot agree."},
    ]
    if implementation is not None:
        checks.append({'label':'Original numerical implementation retained','passed':True,
                       'detail':'First-party solver source was captured before execution, checked unchanged at completion and hash-verified for this export.'})
    limitations = [
        "Educational lossless, nondispersive slab; grid and PML convergence have not been established.",
        "Ez uses arbitrary source units. No normalized transmission, S-parameters, or mode-purity claim.",
        "Meep current-line and FDTDX directed-plane source amplitudes are not cross-solver calibrated.",
        "SHA256 identifies these exported file bytes; it is not a signature or an accuracy certificate.",
    ]
    if is3d:
        limitations = [
            "Commercial solver agreement has not been validated. No matched Lumerical, Tidy3D or COMSOL reference run is attached.",
            "Finite-height lossless, nondispersive straight waveguide. Resolution/PML sensitivity is not a convergence certificate.",
            "Ex/Ey/Ez are final-time electric fields in arbitrary source units; no normalized transmission, S-parameters or mode-purity result.",
            "Meep current-sheet and FDTDX directed-plane sources are not cross-solver amplitude calibrated.",
            str(metadata.get("field_sampling", "Read metadata for component sampling and material-grid conventions.")),
            "SHA256 identifies exported bytes; it is not a signature or an accuracy certificate.",
        ]
    if isports:
        checks[1] = {'label':'Measured nonzero incident reference','passed':bool(np.any(spectra['incident_flux']>0)),
                     'detail':'The straight-guide pulse produces measured power. A zero final ringdown field is allowed.'}
        checks.append({'label':'Reference and device settling','passed':all(metadata['settlement'][s]['settled'] for s in ('reference','device')),
                       'detail':'Each stage must satisfy its requested energy and spectrum criteria; a failed check leaves its spectrum unqualified. This is not mesh convergence.'})
        checks.append({'label':'Qualified spectral bins','passed':bool(np.all(spectra['valid_bin'])),
                       'detail':f"{int(np.sum(spectra['valid_bin']))} of {len(spectra['valid_bin'])} bins have settled runs and sufficient incident power. Unqualified bins remain marked."})
        limitations = ['2D invariant-z waveguide, lossless nondispersive materials. This does not qualify finite-height 3D port measurements.',
                       'R and T are total power through finite monitor apertures normalized to a separate straight-guide incident run; they are not complex modal S-parameters.',
                       '1-R-T is uncollected flux, including lateral radiation and numerical/monitor error; it is not absorption.',
                       'Final Ez ringdown samples use arbitrary source units. Their amplitude is not a transmission measurement.',
                       'The CSV retains raw ratios with valid_bin flags; unqualified bins must not be treated as settled measurements.',
                       'CPU source-mode preparation may accompany GPU FDTD; execution metadata identifies both.',
                       'SHA256 identifies exported bytes, not accuracy. Grid, boundary and source sensitivity require independent checks.']
    if ismodal:
        checks[1] = {'label':'Measured incident modes from both directions','passed':bool(np.all(np.max(abs(modal['incident_amplitude'])**2,axis=0)>0)),
                     'detail':'Both references contain actual incident modal power. A decayed final volume can be zero.'}
        checks.extend([
            {'label':'Four directional settling checks','passed':all(metadata['settlement'][s]['settled'] for s in STAGES),
             'detail':'Every reference/device excitation must meet the requested energy and complex-spectrum stability criteria.'},
            {'label':'Guided channel and qualified S-matrix samples','passed':bool(np.all(modal['valid_bin'])),
             'detail':f"{int(np.sum(modal['valid_bin']))} of {len(modal['valid_bin'])} bins qualified; invalid samples stay flagged, not forced to zero."}])
        limitations = ['One Ey-like fundamental guided channel at each finite-height port; higher modes and radiation are not included in this 2×2 matrix.',
                       'Complex S is measured at the recorded physical reference planes with the recorded unit-power mode gauge. No fitted phase, amplitude calibration or automatic de-embedding.',
                       'The materials are lossless and nondispersive. Residual modal power includes radiation, other modes and numerical error; it is not absorption.',
                       'Settling and reciprocity are diagnostics, not mesh/PML convergence or commercial-solver agreement.',
                       'Phase becomes undefined near zero amplitude; the raw complex samples are retained.',
                       'Source mode preparation is local on CPU; FDTD follows the explicitly selected CPU or NVIDIA target.',
                       'The displayed final-time volume is captured from the forward device run after pulse decay; it is not a reconstructed steady-state field.',
                       'SHA256 identifies exported file bytes, not mathematical accuracy.']
    assumptions = metadata.get("assumptions", metadata.get("notes", metadata.get('limitations',[])))
    if isinstance(assumptions, str):
        assumptions = [assumptions]
    from .runtime import ROOT
    installed = ROOT.name == '_app' and ROOT.parent.name == 'isophotonix'
    command = ("isophotonix run config.json --output reproduced-run" if installed else
               ".venv/bin/python scripts/run_simulation.py config.json --output runs/reproduced-run")
    notes = ["Copy config.json from the export and use the installed CLI." if installed else
             "Run from the repository root after copying config.json from this export.",
             "Use a new output directory and install the recorded solver/device environment first.",
             "The command preserves the explicit solver and device; it never switches GPU to CPU."]
    timings = metadata.get("timings") or {key: metadata[key] for key in
        ("setup_seconds", "compile_seconds", "compute_seconds", "total_seconds") if key in metadata}
    passport = {
        "schema_version": 1, "title": "Waveguide run passport", "run_id": job["id"],
        "created_at": job.get("created_at"), "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "solver": metadata.get("solver", config["solver"]),
        "requested_device": config["device"], "actual_device": metadata.get("actual_device", "Not recorded"),
        "device_name": metadata.get("device_name", metadata.get("actual_device", "Not recorded")),
        "versions": metadata.get("versions", {}), "source": metadata.get("source", {}),
        "boundaries": metadata.get("boundaries", {}), "source_assumptions": assumptions,
        "numerical": {"field_component": metadata.get("field_component", "Ez"),
            "field_units": metadata.get("field_units", "Not recorded"), "field_shape": list(field.shape),
            "frame_count": frame_count, "requested_duration_fs": config.get("duration_fs"),
            "actual_duration_fs": metadata.get("simulated_time_fs", metadata.get("actual_duration_fs")),
            "precision": metadata.get("precision", "Not recorded"), "timings": timings,
            **({"stage_performance": metadata["performance"]} if metadata.get("performance") else {})},
        "checks": checks, "files": files,
        "array_sha256": next(record["sha256"] for record in files if record["name"] == "arrays.npz"),
        "reproduce": {"command": command, "notes": notes}, "reproduce_command": command,
        "reproduction_notes": notes, "limitations": limitations,
    }
    if job.get('host_memory_observation'):
        passport['numerical']['host_memory_observation']=job['host_memory_observation']
    if job.get('queue',{}).get('resources'):
        passport['numerical']['planned_resources']=job['queue']['resources']
    if is3d:
        passport["numerical"].update(dimensions="3D", components=["Ex", "Ey", "Ez"],
                                      array_order="component,z,y,x", field_sampling=metadata.get("field_sampling"))
    if isvectorcell or isvectoreme:
        passport['checks'][0].update(detail='The native complex fields, modal response and spatial sampling passed their numerical consistency checks.')
        passport['checks'][1].update(label='Nonzero complex electric field',detail='At least one native electric field sample has nonzero magnitude.')
        passport['checks'][2].update(label='Consistent native sampling',detail=coordinate_detail)
        passport['numerical'].update(field_component=component,study_type=config['study_type'])
    if isvectorcell:
        native=metadata['result']
        passport['title']='Doubly periodic polarization passport'
        passport['source']={'polarizations':['x','y'],'normal_incidence':True,'reference':'independent empty cell'}
        passport['boundaries']={'x':'periodic','y':'periodic','z':'PML'}
        passport['numerical'].update(dimensions='3D',components=['Ex','Ey'],zero_order_power_sum=native['zero_order_power_sum'],
                                     stages=native['stages'],reference=native['reference'])
        passport['checks'].append({'label':'Late field change below 0.001','passed':native['settled'],
                                   'detail':'Both polarizations are checked against their own incident reference.'})
        passport['limitations']=['One centred lossless rectangular post in a square subwavelength lattice in air.',
                                 'This measurement covers normally incident zero-order scattering only.']
    if isvectoreme:
        passport['title']='Finite-height full-vector modal expansion passport'
        ports=config['mode_count']
        passport['source']={'normalization':'One incident physical mode at a time with unit axial power.',
                            'channel_order':[f'{side} mode {mode+1}' for side in ('left','right') for mode in range(ports)]}
        passport['source_assumptions']=['At the initial wavelength the largest transverse electric sample defines a real-positive modal gauge. Wavelength tracking aligns later modes by overlap.',
            'Backward waves have the same tangential electric field and opposite tangential magnetic field. The saved reference planes set propagation phase.']
        recovered=[dict(wavelength_um=w['wavelength_um'],section=i+1,mode=j+1,**m['open_port_identity'])
                   for w in metadata['wavelengths'] for i,group in enumerate(w['modes']) for j,m in enumerate(group)
                   if 'open_port_identity' in m]
        if recovered:
            passport['numerical']['open_port_identities']=recovered
            passport['source_assumptions'].append('After rejecting an absorbing-layer pole, the open eigenfield gauge is aligned to the same-material periodic seed using its signed tangential electric and magnetic field overlap.')
        thickness=config['pml_um']
        passport['boundaries']={'x':'Analytic modal terminals at the saved reference planes.',
            'y,z':'Periodic outer grid with stretched-coordinate absorbing layers.' if thickness else 'Periodic transverse supercell.',
            'transverse_pml_um':thickness}
        passport['numerical'].update(dimensions='3D piecewise uniform',reference_planes_x_um=metadata['reference_planes_x_um'],
            field_units='Unit axial-power incident modes and signed coherent modal power.',mode_count=ports,
            auxiliary_mode_count=config.get('auxiliary_mode_count',0),**_vector_eme_record(config,metadata,vector_data))
        if implementation is not None:
            passport['numerical']['implementation_snapshot']=implementation
        passport['checks'].append({'label':'Native eigenmode and junction checks','passed':metadata['qualified'],
                                   'detail':'The wavelength and incident-channel records show mode, interface and power checks.'})
        passport['limitations']=['The finite transverse basis and window limit discontinuity and radiation accuracy. Review each input and repeat over basis sizes, meshes and transverse windows.',
            'The signed scattering matrix is referenced to the stated planes. Phase near a zero coefficient is sensitive to numerical error.',
            'Passing internal checks does not establish scattering agreement with independent time-domain or commercial solvers. A power remainder can include truncation and radiation.']
    if isfdfd:
        passport['title']='Finite-difference diffraction passport'
        passport['numerical'].update(study_type='periodic-fdfd',dimensions='2D TE periodic cell',field_component='Ey',
            grid_shape=metadata['grid_shape'],cell_pitch_um=metadata['cell_pitch_um'],relative_residual=metadata['relative_residual'],
            flux_imbalance=metadata['flux_imbalance'],reference_planes=metadata['reference_planes'])
        passport['limitations']=['Periodic lossless rectangular layers, electric field along invariant bars.',
            'Unresolved exterior thresholds withhold the bin. Same-mesh residual and flux closure do not establish mesh convergence.']
    if isstatic:
        passport['title'] = 'Electrostatic capacitance passport'
        passport['numerical'].update(study_type='electrostatic-capacitance', dimensions='2D static y-z cross section',
                                     capacitance=metadata['capacitance'])
        passport['checks'][0] = {'label':'Finite signed potential and electric fields', 'passed':True, 'detail':coordinate_detail}
        passport['checks'].append({'label':'Gauss law, electrode balance and energy-derived capacitance', 'passed':True,
                                   'detail':'Reconstructed from the stored potential and signed displacement on every cell face.'})
        passport['limitations'] = [metadata['scope'], 'Capacitance is per unit length. A finite-device measurement also depends on its end fields.']
    if iswave:
        passport['title']='Scalar wave propagation passport'
        passport['numerical'].update(study_type='scalar-angular-spectrum',dimensions='2D transverse field on physical z planes',
                                     propagation_distances_um=wave['distance_um'].tolist(),timings=metadata['timings'])
        passport['checks'][0]={'label':'Finite native complex scalar fields','passed':True,'detail':coordinate_detail}
        passport['checks'].append({'label':'Sampled angular transfer and window qualification','passed':bool(wave['plane_qualified'].all()),
            'detail':f"{int(wave['plane_qualified'].sum())} of {len(wave['plane_qualified'])} optical planes meet all sampling limits."})
        passport['source_assumptions']=['Specified coherent scalar input at the source plane. Normalized flux has arbitrary units.']
        passport['limitations']=[metadata['scope'],'An under-resolved spectrum or truncated domain disqualifies a plane and its phase.']
    if iseme:
        good=int(eme['valid_bin'].sum());bins=len(eme['valid_bin'])
        passport['title']='Finite-wall modal scattering passport'
        passport['numerical'].update(dimensions='2D scalar TE with transverse PEC walls',study_type='planar-eme',
                                     reference_planes_x_um=metadata['reference_planes_x_um'],mode_count=config['mode_count'])
        passport['checks'][0]={'label':'Scattering and physical fields','passed':bool(eme['computed_bin'].any()),'detail':coordinate_detail}
        passport['checks'].append({'label':'Bilateral modal qualification','passed':good==bins,'detail':f'{good} of {bins} samples passed retained-channel, flux, reciprocity and interface checks.'})
        passport['source_assumptions']=['The fundamental mode of each port is separately excited with unit power and a fixed real electric gauge.']
        passport['limitations']=['Isotropic piecewise-constant xy sections with physical transverse conducting walls and invariant z.',
                                 'The fundamental 2×2 submatrix can transfer power to additional open modes. Weak or unresolved phases are masked.']
    if isbeamz:
        n=int(planar['valid_bin'].sum());total=len(planar['valid_bin'])
        passport['title']='Planar pulse propagation passport'
        passport['numerical'].update(study_type='beamz-planar',dimensions='2D invariant z',native_frames=frame_count,
            electric_sampling_planes_x_um=metadata['geometry_summary']['planes_x_um'],modal_reference_planes_x_um=metadata['amplitude_planes_x_um'])
        passport['checks'][0]={'label':'Finite native E/H and signed projections','passed':True,'detail':coordinate_detail}
        passport['checks'].append({'label':'Single-mode transfer qualification','passed':n==total,'detail':f'{n} of {total} samples met incident signal, residual, condition and late window tests.'})
        passport['source_assumptions']=['Only the left fundamental Ez mode is launched. A matched straight reference supplies the incident amplitude.']
        passport['limitations']=['Lossless isotropic two-dimensional structure, invariant along z. Higher-order and radiated waves contribute to the modal residual.',
            'Backward coefficient uses the native Hy half-cell reference. Weak or unqualified transfer phases are masked.']
    if isstrip:
        m=metadata['metrics']
        passport['title']='Finite rectangular strip vector mode'
        passport['numerical'].update(study_type='strip-vector-modes',field_component='Ex, Ey, Ez',
            field_units='unit integrated forward modal power',precision='complex128',metrics=m,points=metadata['point_samples'])
        passport['checks'].append({'label':'Native guided mode checks','passed':m['qualified'],
            'detail':', '.join(m['qualification_reasons']) or 'Signed power, fixed frequency, transverse confinement, physical samples, polarization and group velocity passed.'})
        passport['source']={'mode':config['family'],'wavelength_um':config['wavelength_um'],'direction':'+x'}
        passport['boundaries']={'y,z':'Transverse periodic supercell','x':'Translation invariant'}
        passport['limitations']=['One real, lossless rectangular guide, infinitely long along x. Its drawn length is illustrative.',
            'Refine the transverse grid and window independently. Reported area uses the full vector electric intensity.']
    if ismode:
        count=int(mask.sum());resolved=int(modes['qualified'].sum())
        passport['title']='Guided slab-mode run passport'
        passport['numerical'].update(study_type='slab-modes',dimensions='1D transverse',components=['Ex','Ey','Ez','Hx','Hy','Hz'],
            native_mode_wavelength_pairs=count,analytic_comparison_passed=resolved,transverse_y_samples=len(modes['y_um']))
        passport['checks'][0]={'label':'Native guided modes and physical masks','passed':True,'detail':'Computed pairs contain finite vector fields; excluded branches have defined reasons.'}
        passport['checks'][1]={'label':'Forward unit-power modes','passed':bool(count),'detail':f'{count} native mode and wavelength pairs have positive unit flux.'}
        passport['checks'].append({'label':'Analytic profile and dispersion checks','passed':bool(count and resolved==count),
            'detail':f'{resolved} of {count} computed pairs passed; physical cutoffs and insufficient cladding remain identified separately.'})
        passport['limitations']=['Lossless symmetric planar slab with one invariant transverse coordinate and constant material indices.',
            'Transverse squared profile overlap is a shape comparison; its value does not give junction transmission.',
            'Modes near cutoff can require a larger cladding domain. Native MPB fields occupy a finite periodic supercell.']
    if isperiodic:
        mask=spectral['valid_bin']
        errors=np.abs(1-spectral['power_r'][mask].sum(axis=1)-spectral['power_t'][mask].sum(axis=1))
        passport['title']='Periodic diffraction run passport'
        passport['numerical'].update(study_type=config['study_type'],dimensions='2D',components=[metadata['field_component']],
            retained_fourier_orders=len(spectral['orders']),wavelength_samples=len(mask),sampled_field_is_complex=bool(field.size),field_omission_reason=metadata.get('field_reason'))
        passport['checks'][1]={'label':'Resolved diffraction samples','passed':bool(mask.all()),
            'detail':f'{int(mask.sum())} of {len(mask)} wavelengths furnished a resolved scattering matrix column.'}
        passport['checks'].append({'label':'Lossless normal power balance','passed':bool(mask.all() and np.all(errors<1e-9)),
            'detail':'Sum all propagating reflected and transmitted order powers. Evanescent waves carry no net normal flux.'})
        passport['limitations']=['One-dimensional lateral periodicity, real constant refractive indices, pure TE or TM incidence.',
            'Field is the complex spectral solution sampled inside the stack. Overall finite-device or fiber efficiency requires a separate model.',
            'Power conservation alone does not establish convergence with Fourier order.']
    if isfilm:
        passport['title']='Passive Lorentz film run passport'
        passport['source']={'field_component':'Ex','z_um':metadata['source_z_um'],'incident_medium':'vacuum'}
        passport['boundaries']={'z':'PML','pml_um':config['pml_um'],'xy':'infinite uniform planar film'}
        passport['numerical'].update(study_type='causal-film-1d',dimensions='1D',components=['Ex'],
            frequency_bins=len(film['valid_bin']),valid_frequency_bins=int(np.sum(film['valid_bin'])),
            reference_planes_z_um=metadata['face_z_um'],stage_records=metadata['stage_records'],
            phase_convention=metadata['phase_convention'])
        passport['checks'][1]={'label':'Finite broadband reference and film measurements','passed':bool(np.all(film['valid_bin'])),
            'detail':'Measured reference excitation and both stages must satisfy every per-bin DFT stability check.'}
        if config.get('heat_flow'):
            passport['numerical']['steady_film_heat']=metadata['heat_flow']
        passport['limitations']=['Infinite, uniform, isotropic film at normal incidence with vacuum on each side.',
            'A sampled Lorentz model is evaluated over its declared band. Agreement with analytical Maxwell theory does not validate an experimental material fit.',
            'Measured powers, phase and absorption are subject to interface registration, grid, boundary and time convergence.']
    if iscavity:
        from .dbr_results import analyze_dbr,matches_record
        audit=analyze_dbr(film,config)
        if not matches_record(audit,metadata['loss_accounting']):raise ValueError('Saved DBR loss report disagrees with native traces.')
        if config.get('active_model') and audit['qualified']:
            from .laser_rates import validate_rate_arrays
            validate_rate_arrays(film,config['active_model'],audit,metadata['active_model'])
            passport['numerical']['active_carrier_photon_model']=metadata['active_model']
        passport['title']='DBR cavity loss and effective sheet laser passport' if config.get('active_model') else 'Passive DBR cavity loss passport'
        passport['numerical'].update(study_type='dbr-cavity-1d',dimensions='1D',components=['Ex'],loss_accounting=audit)
        passport['limitations']=[audit['limitations']]
    if islayout:
        passport['title'] = 'Finite-layout electric field passport'
        passport['numerical'].update(study_type='layout-3d', physical_layout=metadata['geometry_translation'])
        if config.get('field_probe_um'):
            passport['numerical']['point_probe']=metadata['field_probe']
        if metadata['geometry_translation'].get('native_lorentz'):
            passport['numerical']['native_material_probes']=metadata['material_probes']
            if config['solver']=='fdtdx':
                from .ade_evidence import validate_ade
                with np.load(output/'arrays.npz',allow_pickle=False) as raw:
                    passport['numerical']['auxiliary_polarization_check']=validate_ade(raw,metadata,config)
        if any(m['model']=='uniaxial' for m in config['geometry'].get('materials',[])):
            from .causal_layout import tensor_records
            with np.load(output/'arrays.npz',allow_pickle=False) as raw:
                entries=tensor_records(raw,metadata)
            if entries:passport['numerical']['constitutive_tensors']=entries
        passport['limitations'] = ['Finite structures driven by a point Ey current at the recorded position.',
            'Field amplitudes use solver-specific source units. Near-source samples are especially mesh-sensitive.',
            'Staircase geometry and PML need refinement for quantitative comparisons.',
            'These field snapshots do not supply guided-port transmission, cavity Q or lasing threshold.']
    if istaper:
        from .taper_geometry import taper_geometry
        passport['title'] = 'Finite-height taper field passport'
        passport['numerical'].update(study_type='taper-3d', physical_layout=taper_geometry(config))
        passport['limitations'][1] = 'One lossless finite-height linear taper with matched straight access guides and six-face PML. Quantitative accuracy requires mesh and boundary refinement.'
    if isports:
        passport['numerical'].update(study_type='waveguide-ports-2d',maximum_after_source_fs=config['max_after_sources_fs'],
            field_time_fs=metadata.get('field_time_fs'), frequency_bins=len(spectra['valid_bin']),
            valid_frequency_bins=int(np.sum(spectra['valid_bin'])), settlement=metadata['settlement'],
            normalization=metadata.get('normalization',metadata.get('monitor',{})),
            array_order='Final field[y,x]; spectra indexed by increasing wavelength; native complex monitor streams are solver-specific.')
    if ismodal:
        passport['title'] = 'Finite-height modal S-parameter run passport'
        passport['numerical'].update(study_type=config['study_type'], frequency_bins=len(modal['valid_bin']),
            valid_frequency_bins=int(np.sum(modal['valid_bin'])), settlement=metadata['settlement'],
            ports=metadata['ports'], maximum_after_source_fs=config['max_after_sources_fs'],
            field_capture_stage=metadata.get('field_capture_stage'), field_time_fs=metadata.get('field_time_fs'),
            s_matrix_order='s[frequency,outgoing port,incoming port]; increasing wavelength')
    if config.get('study_type') == 'taper-ports-3d':
        passport['title'] = 'Finite-height taper modal S-parameter passport'
        passport['limitations'][2] = 'Two uniform incident references match their respective taper ends. Each output mode is normalized at its own port.'
        passport['numerical']['port_neff_real'] = modal['mode_neff_ports'].real.tolist()
    if 'project' in job:
        identity = job['project']
        project_file = _project_file(output, identity, config)
        files.append(project_file)
        passport['project'] = dict(identity)
    manifest = {"schema_version": 1, "algorithm": "sha256", "run_id": job["id"],
                "files": {record["name"]: {"sha256": record["sha256"], "size_bytes": record["size_bytes"]}
                          for record in files}}
    if 'project' in passport:
        manifest['project'] = passport['project']
    return passport, manifest


def passport_html(passport):
    """Standalone, escaped HTML; no network, scripts, fonts, or external assets."""
    def rendered(value):
        return escape(value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False))

    checks = "".join(f"<li><strong>{'PASS' if check['passed'] else 'FAIL'} · {rendered(check['label'])}</strong>"
                     f"<br>{rendered(check['detail'])}</li>" for check in passport["checks"])
    files = "".join(f"<tr><td>{rendered(item['name'])}</td><td>{item['size_bytes']:,}</td>"
                    f"<td><code>{rendered(item['sha256'])}</code></td></tr>" for item in passport["files"])
    limits = "".join(f"<li>{rendered(value)}</li>" for value in passport["limitations"])
    sections = "".join(f"<h2>{title}</h2><pre>{rendered(passport[key])}</pre>" for title, key in
                        [("Physical configuration · µm and fs", "config"), ("Numerical record", "numerical"),
                         ("Solver and runtime versions", "versions"), ("Source", "source"),
                         ("Boundaries", "boundaries"), ("Recorded source assumptions", "source_assumptions")])
    if 'project' in passport:
        sections = f"<h2>Project and selected study</h2><pre>{rendered(passport['project'])}</pre>" + sections
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{rendered(passport['title'])}</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:980px;margin:40px auto;padding:0 24px;color:#172b3a;background:#f7fafb}}h1{{line-height:1.15}}h2{{margin-top:30px}}.tag{{color:#176854;font-weight:bold}}pre,code{{font-family:ui-monospace,monospace;overflow-wrap:anywhere;white-space:pre-wrap}}pre{{background:white;border:1px solid #d7e2e7;border-radius:8px;padding:16px}}table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #d7e2e7}}li{{margin-bottom:10px}}small{{color:#4c6473}}</style>
<p class="tag">IsoPhotonIX · LOCAL COMPUTE</p><h1>{rendered(passport['title'])}</h1>
<p>An inspectable record of actual saved solver output. These checks describe the files, not scientific convergence.</p>
<p><strong>Run:</strong> {rendered(passport['run_id'])}<br><strong>Solver:</strong> {rendered(passport['solver'])}<br>
<strong>Requested target:</strong> {rendered(passport['requested_device'])}<br><strong>Recorded actual device:</strong> {rendered(passport['actual_device'])} · {rendered(passport['device_name'])}<br>
<strong>Created:</strong> {rendered(passport['created_at'])}</p>
<h2>Observed checks</h2><ul>{checks}</ul>{sections}
<h2>File manifest · SHA256</h2><p>These hashes identify the original result files included with this passport.</p>
<table><thead><tr><th>File</th><th>Bytes</th><th>SHA256</th></tr></thead><tbody>{files}</tbody></table>
<h2>Reproduce this configuration</h2><pre>{rendered(passport['reproduce_command'])}</pre>
<ul>{''.join(f'<li>{rendered(note)}</li>' for note in passport['reproduction_notes'])}</ul>
<h2>Limitations</h2><ul>{limits}</ul><small>Generated {rendered(passport['generated_at_utc'])}. Open this file locally; no internet connection is needed.</small></html>"""

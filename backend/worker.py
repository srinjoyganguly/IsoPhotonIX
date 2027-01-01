"""Isolated numerical worker. Exits nonzero if output or placement is invalid."""
import importlib
import json
import sys
from pathlib import Path


def main():
    config_path, output = map(Path, sys.argv[1:3])
    config = json.loads(config_path.read_text())
    if config["solver"] not in ("meep", "fdtdx", "fourier-modal","fdfd","mpb","eigenmode-expansion","vector-eme","electrostatic-fvm","beamz","angular-spectrum"):
        raise ValueError("Unknown solver")
    from .solver_environment import worker_guard
    with worker_guard(config["solver"], config["device"]):
        _dispatch(config, output)


def _dispatch(config, output):
    from .solver_environment import requires_guide_reservation, planned_grid, guide_reservation, native_target_matches
    grid = planned_grid(config) if config.get("study_type") == "waveguide-3d" else None
    from .source_snapshot import capture_implementation, verify_implementation
    implementation = capture_implementation(output)
    print(f"Starting {config['solver']} on explicitly requested {config['device']}", flush=True)
    ismodal = (config.get("schema_version"),config.get("study_type")) in (
        (4,"waveguide-ports-3d"), (7,"taper-ports-3d"))
    istaper = config.get("schema_version") == 5 and config.get("study_type") == "taper-3d"
    islayout = config.get("schema_version") == 6 and config.get("study_type") == "layout-3d"
    is3d = islayout or istaper or ismodal or config.get("schema_version") == 2 and config.get("study_type") == "waveguide-3d"
    isports = config.get("schema_version") == 3 and config.get("study_type") == "waveguide-ports-2d"
    suffix = {1: "_adapter", 2: "3d_adapter", 3: "_ports_adapter", 4: "_ports3d_adapter", 5: "_taper", 6: "_layout", 7: "_ports3d_adapter"}
    version = config.get("schema_version", 1)
    if version==16 or config['solver']=='fdfd':
        if (version,config.get('study_type'),config['solver'],config['device'])!=(16,'periodic-fdfd','fdfd','cpu'):
            raise ValueError('The periodic frequency-domain solver requires an explicit CPU target and TE study.')
        from .fdfd_results import acquire,read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='fdfd',requested_device='cpu',implementation_snapshot=implementation)
        read_arrays(output,config,metadata)
        verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Recorded finite-difference grid fields, residuals and complex outgoing diffraction orders.',flush=True)
        return
    if version == 15 or config['solver'] == 'electrostatic-fvm':
        if (version, config.get('study_type'), config['solver'], config['device']) != (15, 'electrostatic-capacitance', 'electrostatic-fvm', 'cpu'):
            raise ValueError('Unsupported electrostatic study or execution target.')
        from .electrostatic_results import acquire, read_arrays
        metadata = acquire(config, output)
        metadata.update(config=config, requested_solver=config['solver'], requested_device=config['device'],
                        implementation_snapshot=implementation)
        read_arrays(output, config, metadata)
        verify_implementation(output, implementation)
        (output/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
        print('Recorded signed static fields, electrode charges and capacitance from charge and energy.', flush=True)
        return
    if version==13 or config['solver']=='angular-spectrum':
        if (version,config.get('study_type'),config['solver'])!=(13,'scalar-angular-spectrum','angular-spectrum') or config['device'] not in ('cpu','gpu'):
            raise ValueError('Invalid scalar wave study type or physical target.')
        from .scalar_wave_solver import acquire
        from .scalar_wave_results import read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver=config['solver'],requested_device=config['device'],implementation_snapshot=implementation)
        read_arrays(output,config,metadata);verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Recorded complex scalar fields, sampling masks, conserved axial flux and padded-window diagnostics.',flush=True)
        return
    if version==24:
        if (config.get('study_type'),config['solver'],config['device'])!=('vector-periodic-cell','meep','cpu'):
            raise ValueError('Select the native Meep CPU vector-cell study.')
        from .vector_cell_results import acquire, read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='meep',requested_device='cpu',implementation_snapshot=implementation)
        read_arrays(output,metadata);verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        return
    if version==23 or config['solver']=='vector-eme':
        if (version,config.get('study_type'),config['solver'],config['device'])!=(23,'vector-eme','vector-eme','cpu'):
            raise ValueError('Full-vector EME requires its explicit local CPU target.')
        # Native sparse factorization and degenerate eigenspaces are sensitive to
        # threaded reduction order. Set this before importing numerical libraries.
        import os
        for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
            os.environ[key]='1'
        from .vector_eme_results import acquire,read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='vector-eme',requested_device='cpu',implementation_snapshot=implementation)
        read_arrays(output,config,metadata);verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Recorded six vector field components, complex modal propagation constants and bidirectional scattering.',flush=True)
        return
    if version==14 or config['solver']=='eigenmode-expansion':
        if (version,config.get('study_type'),config['solver'],config['device'])!=(14,'planar-eme','eigenmode-expansion','cpu'):
            raise ValueError('Unsupported mode-matching study or execution target.')
        from .eme_results import acquire,read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver=config['solver'],requested_device='cpu',implementation_snapshot=implementation)
        read_arrays(output,config,metadata);verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Computed bilateral mode scattering, all-channel powers, interface jumps and field reconstruction.',flush=True)
        return
    if version==12 or config['solver']=='beamz':
        if (version,config.get('study_type'),config['solver'])!=(12,'beamz-planar','beamz') or config['device'] not in ('cpu','gpu'):
            raise ValueError('Unsupported BeamZ propagation geometry or execution target.')
        import os
        os.environ['JAX_PLATFORMS']='cuda' if config['device']=='gpu' else 'cpu'
        from .beamz_planar_solver import acquire
        from .beamz_planar_results import read_arrays
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='beamz',requested_device=config['device'],implementation_snapshot=implementation)
        read_arrays(output,config,metadata);verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Recorded native BeamZ reference, device fields, signed modal coefficients and eligibility.',flush=True)
        return
    if version==17:
        from .strip_mode_solver import acquire
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='mpb',requested_device='cpu',implementation_snapshot=implementation)
        from .strip_mode_results import read_fields
        read_fields(output,config,metadata)
        verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Stored full-vector transverse strip fields, power flow and modal diagnostics.',flush=True)
        return
    if version==11 or config['solver']=='mpb':
        if (version,config.get('study_type'),config['solver'],config['device'])!=(11,'slab-modes','mpb','cpu'):
            raise ValueError('Unsupported MPB geometry or execution target.')
        from .slab_mode_results import acquire,read_modes
        metadata=acquire(config,output)
        metadata.update(config=config,requested_solver='mpb',requested_device='cpu',precision='complex128',field_units='unit forward modal power',
                        implementation_snapshot=implementation)
        read_modes(output,config,metadata)
        verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Native MPB modes, complex vector fields, group indices and cutoff masks saved.',flush=True)
        return
    if config['solver']=='fourier-modal' or version==9:
        if version!=9 or config['solver']!='fourier-modal' or config.get('study_type') not in ('periodic-te','periodic-tm'):
            raise ValueError('Unknown periodic solver version or type.')
        from .periodic_results import acquire, read_arrays
        metadata=acquire(config,output)
        read_arrays(output,config)
        verify_implementation(output,implementation)
        metadata.update(config=config,requested_solver=config['solver'],requested_device=config['device'],
                        implementation_snapshot=implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Periodic solve complete; physical diffraction coefficients and sampled fields saved.',flush=True)
        return
    if version==10 and config.get('study_type')=='dbr-cavity-1d':
        import numpy as np
        import time
        started=time.perf_counter()
        from .dbr_cavity import compile_scene,acquire
        from .dbr_results import analyze_dbr
        cfg=compile_scene(config);arrays,meta=acquire(cfg)
        audit=analyze_dbr(arrays,config)
        if config.get('active_model'):
            if audit['qualified']:
                from .laser_rates import measured_model
                solving=time.perf_counter()
                active,meta['active_model']=measured_model(config['active_model'],audit)
                meta['active_model']['compute_seconds']=time.perf_counter()-solving
                arrays.update(active)
            else:
                meta['active_model']={'qualified':False,'reasons':audit['reasons']}
        np.savez_compressed(output/'arrays.npz',**arrays)
        import hashlib
        meta['arrays_sha256']=hashlib.sha256((output/'arrays.npz').read_bytes()).hexdigest()
        meta.update(config=config,requested_solver=config['solver'],requested_device=config['device'],device='cpu',
            device_name='CPU',dimensions=1,field_shape=list(arrays['field'].shape),field_units='Arbitrary source units',
            actual_duration_fs=float(arrays['time_um_c'][-1]/.299792458),time_step_fs=.5/config['resolution']/.299792458,
            total_seconds=time.perf_counter()-started,versions={k:meta[v] for k,v in [('meep','version'),('numpy','numpy'),('python','python')]},
            implementation_snapshot=implementation,loss_accounting=audit)
        if config.get('active_model') and audit['qualified']:meta['versions']['scipy']=meta['active_model']['scipy_version']
        verify_implementation(output,implementation)
        (output/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
        print('Passive DBR free-field decay, native energies and both leakage channels saved.',flush=True)
        return
    if version==8 and config.get('study_type')=='causal-film-1d':
        from .adapters.meep_causal_film import run
        metadata=run(config,output)
        from .film_results import validate_arrays
        validate_arrays(output,config)
        verify_implementation(output,implementation)
        metadata.update(config=config,requested_solver=config['solver'],requested_device=config['device'],
                        implementation_snapshot=implementation)
        (output/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
        print('Causal film complete; synchronized one-dimensional fields and complex spectra saved.',flush=True)
        return
    if version not in suffix or version == 5 and not istaper or version == 6 and not islayout or version == 7 and not ismodal:
        raise ValueError("Unknown worker study version or type.")
    adapter = importlib.import_module(f"backend.adapters.{config['solver']}{suffix[version]}")
    with guide_reservation(grid):
        metadata = adapter.run(config, output)
    import numpy as np
    with np.load(output/"arrays.npz") as data:
        if is3d:
            # NPZ members are decompressed on each access. Reuse the validated
            # Ey array for metadata without retaining the entire vector volume.
            from .volume import validate_volume
            field = validate_volume(data, allow_zero=ismodal, config=config)["field"]
            if islayout and config.get('field_probe_um'):
                from .causal_layout import probe_arrays
                probe_arrays(data,metadata)
                if config['solver']=='fdtdx':
                    from .ade_evidence import validate_ade
                    validate_ade(data,metadata,config)
        else:
            for name in ("field", "epsilon", "x_um", "y_um"):
                if name not in data or not np.isfinite(data[name]).all():
                    raise RuntimeError(f"Invalid or missing numerical array: {name}")
            field = data["field"]
            if field.ndim != 2 or field.shape != data["epsilon"].shape:
                raise RuntimeError("Field and permittivity must be matching 2D arrays.")
            if field.shape != (len(data["y_um"]), len(data["x_um"])):
                raise RuntimeError("Array shape does not match coordinate axes.")
        if not (isports or ismodal) and not np.any(field):
            raise RuntimeError("Simulation returned only zero fields.")
        metadata["field_peak_abs"] = float(np.max(np.abs(field)))
        metadata["field_shape"] = list(field.shape)
        del field
    metadata.update(config=config, requested_solver=config["solver"], requested_device=config["device"])
    if requires_guide_reservation(grid) and not native_target_matches(config, metadata):
        raise RuntimeError("Missing or inconsistent Meep CUDA acquisition for the reserved guide.")
    if isports:
        from .spectra import stored_spectrum, spectrum_csv
        spectra = stored_spectrum(output, metadata)
        (output/"spectrum.csv").write_text(spectrum_csv(spectra))
    if ismodal:
        from .sparameters import stored_sparameters, sparameters_csv
        measured = stored_sparameters(output, metadata)
        (output/"sparameters.csv").write_text(sparameters_csv(measured))
    if is3d:
        metadata["commercial_solver_agreement"] = {"status": "not_validated", "reference_runs": [],
            "note": "Execution and internal numerical checks do not establish agreement with Lumerical, Tidy3D or COMSOL. Matched sources, sampling, converged reference data and justified tolerances are required."}
    verify_implementation(output, implementation)
    metadata['implementation_snapshot'] = implementation
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print("Simulation complete; synchronized numerical arrays and provenance saved.", flush=True)


if __name__ == "__main__":
    main()

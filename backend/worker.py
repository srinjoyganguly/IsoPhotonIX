"""Isolated numerical worker. Exits nonzero if output or placement is invalid."""
import importlib
import json
import sys
from pathlib import Path


def main():
    config_path, output = map(Path, sys.argv[1:3])
    config = json.loads(config_path.read_text())
    if config["solver"] not in ("meep", "fdtdx"):
        raise ValueError("Unknown solver")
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
    metadata = adapter.run(config, output)
    import numpy as np
    with np.load(output/"arrays.npz") as data:
        for name in ("field", "epsilon", "x_um", "y_um"):
            if name not in data or not np.isfinite(data[name]).all():
                raise RuntimeError(f"Invalid or missing numerical array: {name}")
        if is3d:
            from .volume import validate_volume
            validate_volume(data, allow_zero=ismodal)
            if islayout and config.get('field_probe_um'):
                from .causal_layout import probe_arrays
                probe_arrays(data,metadata)
        elif data["field"].ndim != 2 or data["field"].shape != data["epsilon"].shape:
            raise RuntimeError("Field and permittivity must be matching 2D arrays.")
        if not is3d and data["field"].shape != (len(data["y_um"]), len(data["x_um"])):
            raise RuntimeError("Array shape does not match coordinate axes.")
        if not (isports or ismodal) and not np.any(data["field"]):
            raise RuntimeError("Simulation returned only zero fields.")
        metadata["field_peak_abs"] = float(np.max(np.abs(data["field"])))
        metadata["field_shape"] = list(data["field"].shape)
    metadata.update(config=config, requested_solver=config["solver"], requested_device=config["device"])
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

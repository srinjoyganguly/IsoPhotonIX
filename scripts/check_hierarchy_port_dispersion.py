"""Compare the measured circuit reference modes with independent exact-section finite elements."""
import argparse
import json
import time
from pathlib import Path

WAVELENGTHS = tuple(1 / (1 / 1.55 + df) for df in (-0.02, 0.0, 0.02))
MESHES = (16, 20, 24, 32, 40, 48, 64)


def store(path, content):
    with path.open("x") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def native_modes(mesh, eigen_mesh, primitive="prism", aperture=(2.0, 2.5)):
    import meep as mp

    # Both native circuit grids put the reference on an integer spatial cell.
    # Translate the upper straight lead by its grid-aligned 1.25 µm.
    mp.verbosity(0)
    prism = mp.Prism([mp.Vector3(x, y, -0.125)
                      for x, y in ((-1.5, -0.25), (1.5, -0.25), (1.5, 0.25), (-1.5, 0.25))],
                     height=0.25, material=mp.Medium(index=3.48))
    geometry = (mp.Block(size=mp.Vector3(3.0,0.5,0.25),center=mp.Vector3(),material=mp.Medium(index=3.48))
                if primitive=="block" else prism)
    sim = mp.Simulation(dimensions=3, cell_size=mp.Vector3(1.0, 4.0, 4.0), resolution=mesh,
                        geometry=[geometry], default_material=mp.Medium(index=1.45),
                        symmetries=[mp.Mirror(mp.Z, phase=1)], Courant=0.5)
    volume = mp.Volume(center=mp.Vector3(), size=mp.Vector3(0, *aperture))
    start = time.monotonic()
    result = []
    try:
        sim.init_sim()
        for wavelength in WAVELENGTHS:
            f = 1 / wavelength
            mp.set_random_seed(0)
            mode = sim.get_eigenmode(f, mp.X, volume, 1, mp.Vector3(f * (3.48 + 1.45) / 2),
                                     parity=mp.ODD_Y + mp.EVEN_Z, resolution=eigen_mesh, eigensolver_tol=1e-12)
            index = float(mode.k.x * wavelength)
            ey = abs(mode.amplitude(mp.Vector3(), mp.Ey))
            if not 1.45 < index < 3.48 or not ey > 1e-8 or mode.group_velocity <= 0:
                raise ValueError("The forward quasi-TE native lead mode was not identified.")
            result.append(dict(wavelength_um=wavelength, neff=index, centre_abs_Ey=ey))
    finally:
        sim.reset_meep()
    return dict(mesh=mesh, eigen_mesh=eigen_mesh, primitive=primitive, aperture_um=list(aperture), modes=result, seconds=time.monotonic()-start,
                solver="Meep " + mp.__version__)


def fem_modes(count, span, flip):
    from scripts.check_measured_corners_fem import solve

    rows = []
    for wave in WAVELENGTHS:
        mode = solve(0.5, 0.25, count, span, flip, 2, top=0.5, wavelength=wave,
                     core=3.48, cladding=1.45, guess=3.475)
        if mode["quasi_te_fraction"] < 0.8:
            raise ValueError("The finite-element eigenmode fails the quasi-TE polarization check.")
        rows.append(dict(wavelength_um=wave, **mode))
    return rows


def acquire(folder, family):
    folder.mkdir(parents=True, exist_ok=True)
    if family in ("native","odd-height"):
        grids = ([(m,m) for m in (12,28,36,44,52,60)] if family=="odd-height"
                 else [(m,m) for m in MESHES]+[(20,32),(20,64)])
        for m, e in grids:
            target = folder / f"native-{m}-{e}.json"
            if not target.exists():
                store(target, native_modes(m,e))
    elif family == "fft-aperture":
        protocol = Path(__file__).resolve().parents[1]/"docs/verification/hierarchy-port-fft-aperture-protocol.json"
        for mesh, windows in json.loads(protocol.read_bytes())["cases"].items():
            m = int(mesh)
            for ny, nz in windows:
                target = folder/f"aperture-{m}-{ny}-{nz}.json"
                if not target.exists():
                    store(target, native_modes(m, m, aperture=(ny/m, nz/m)))
    elif family=="block":
        for m in (16,20,28,44,52,60):
            target=folder / f"block-{m}.json"
            if not target.exists():
                store(target,native_modes(m,m,"block"))
    else:
        for count, span, flip in [(8,3.0,False),(14,3.0,False),(14,4.0,True)]:
            target = folder / f"fem-{count}-{span}.json"
            if not target.exists():
                store(target, fem_modes(count,span,flip))


def assess(folder, acquisitions, tolerances_dir):
    import hashlib
    import math
    import numpy as np

    def read(path):
        return json.loads(path.read_bytes())

    def identity(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def index(rows):
        if len(rows) != len(WAVELENGTHS) or any(
            abs(row["wavelength_um"]-wave)>1e-11 for row, wave in zip(rows,WAVELENGTHS)
        ):
            raise ValueError("A control has a different wavelength order.")
        return np.asarray([r["neff"] for r in rows], dtype=float)

    def maximum(delta):
        return float(np.max(np.abs(delta)))

    files = sorted(p for p in folder.glob("*.json") if p.is_file())
    raw = {p.stem: read(p) for p in files}
    fem = {k:index(v) for k,v in raw.items() if k.startswith("fem-")}
    guide = fem["fem-14-4.0"]
    native = {k:index(v["modes"]) for k,v in raw.items() if not k.startswith("fem-")}
    fem_error = {k:maximum(guide-values) for k,values in fem.items()}
    references = {}
    for m in (16,20):
        directory = acquisitions/f"r{m}-n2-cap300"
        archive = directory/"left_upper-reference.npz"
        key = read(directory/"left_upper-reference.json")["archive_sha256"]
        if key != identity(archive) or not np.allclose(read(directory/"report.json")["wavelength_um"],WAVELENGTHS,rtol=0,atol=1e-12):
            raise ValueError("The original reference field archive or wavelength order has changed.")
        with np.load(archive,allow_pickle=False) as arrays:
            indices = arrays["neff"]
            references[str(m)] = dict(reference_npz_sha256=key,neff=indices.tolist(),
                short_prism_max_difference=maximum(indices-native[f"native-{m}-{m}"]))
    protocol_files = ["hierarchy-port-dispersion-protocol", "hierarchy-parity-mesh-protocol",
                      "hierarchy-port-primitives-protocol", "hierarchy-port-fft-aperture-protocol"]
    fft_windows = read(tolerances_dir/(protocol_files[-1]+".json"))["cases"]
    fft = {}
    for m,pairs in fft_windows.items():
        values = [native[f"aperture-{m}-{ny}-{nz}"] for ny,nz in pairs]
        fft[m] = dict(samples=pairs,maximum_error_to_fem=max(maximum(v-guide) for v in values),
                      max_aperture_change=maximum(values[0]-values[-1]),
                      same_aperture_control_delta=maximum(values[0]-native[f"native-{m}-{m}"]) if len(values)==1 else None)
    original = {m:native[f"native-{m}-{m}"] for m in (20,28,36,44,52,60,64)}
    phase = 2*math.pi*19/np.array(WAVELENGTHS)
    delta = phase*(original[28]-original[20])
    primitive = {key:maximum(v-native[f"native-{key.split('-')[1]}-{key.split('-')[1]}"])
                 for key,v in native.items() if key.startswith("block-")}
    repeat = {key:maximum(v-native[f"native-{key.split('-')[-1]}-{key.split('-')[-1]}"])
              for key,v in native.items() if key.startswith("independent-prism-")}
    straight = {m:maximum(phase*(native[f"aperture-{m}-{pairs[0][0]}-{pairs[0][1]}"]-guide))
                for m,pairs in fft_windows.items()}
    gates = dict(recovered_original_both=all(r["short_prism_max_difference"]<=.0001 for r in references.values()),
                 independent_fem_converged=max(fem_error.values())<=.0005,
                 prism_block_equivalent=max(primitive.values())<=.001,
                 straight_phase_r20_r28=maximum(delta)<=.12,
                 both_fft_windows_agree_with_fem=all(fft[m]["maximum_error_to_fem"]<=.003 for m in ("44","52")),
                 opposed_fft_apertures_agree=all(fft[m]["max_aperture_change"]<=.001 for m in ("44","52")),
                 unchanged_fft_controls=all(fft[m]["same_aperture_control_delta"]<=.0001 for m in ("20","28")))
    return dict(schema="isophotonix-hierarchy-port-dispersion-evidence-v1",wavelength_um=WAVELENGTHS,
                protocol_sha256={k:identity(tolerances_dir/(k+".json")) for k in protocol_files},
                raw_file_sha256={p.name:identity(p) for p in files}, original_full_device_references=references,
                independent_fem={k:v.tolist() for k,v in fem.items()}, independent_fem_max_changes=fem_error,
                native_indices={k:v.tolist() for k,v in native.items()},native_port_seconds={k:v["seconds"] for k,v in raw.items() if "seconds" in v},
                fem_worker_seconds=sum(r["elapsed_s"] for v in raw.values() if isinstance(v,list) for r in v),
                max_primitive_delta=primitive,max_repeated_prism_delta=repeat,fft_aperture=fft,
                equivalent_19um_r20_to_r28_phase_rad=delta.tolist(),equivalent_19um_aligned_vs_fem_max_phase_rad=straight,
                gates=gates,scope="Straight physical guide and projection basis only. Original mesh-sensitive four-port device results remain recorded at their actual reference planes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("native","odd-height","block","fft-aperture","fem","assess"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON report for assessment")
    args = parser.parse_args()
    if args.family == "assess":
        if args.output is None:
            parser.error("The assessment needs an output file.")
        result = assess(args.folder, args.folder.parent, Path(__file__).resolve().parents[1]/"docs/verification")
        store(args.output, result)
    else:
        acquire(args.folder, args.family)

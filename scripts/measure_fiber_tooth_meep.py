"""Independent Meep flux measurement for the continuous physical Tidy3D grating tooth cell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import meep as mp
import numpy as np

PITCH = .620
HEIGHT = 7.2
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/verification/finite-fiber-periodic-tooth-protocol.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def acquire(mesh, wavelength, later, folder):
    if mesh not in (50, 100, 150) or wavelength not in (1.5, 1.55, 1.6) or later not in (240, 480):
        raise ValueError("Use the registered meshes, wavelengths and time windows.")
    if int(os.environ.get("OMP_NUM_THREADS", "0")) != 1:
        raise ValueError("Require single-threaded native Meep on this shared machine.")
    mp.verbosity(0)
    frequency = 1 / wavelength
    kx = frequency * np.sin(np.deg2rad(14.5))
    silicon, oxide = mp.Medium(index=3.47), mp.Medium(index=1.44)
    def bar(width, lo, hi, medium):
        return mp.Block(center=mp.Vector3(0, (lo + hi) / 2), size=mp.Vector3(width, hi-lo, mp.inf),
                        material=medium)
    parts = [bar(mp.inf, -HEIGHT/2, -2, silicon), bar(mp.inf, -2, .68, oxide),
             bar(mp.inf, 0, .1, silicon), bar(.8*PITCH, .1, .26, silicon)]
    record, flux_reference = {}, None
    fields = {}
    for name, geometry in (("reference", []), ("device", parts)):
        source = mp.Source(mp.GaussianSource(frequency, fwidth=.18 * frequency, cutoff=5),
                           component=mp.Ez, center=mp.Vector3(0,1.85), size=mp.Vector3(PITCH,0),
                           amp_func=lambda p: np.exp(2j * np.pi * kx * p.x))
        sim = mp.Simulation(cell_size=mp.Vector3(PITCH,HEIGHT), dimensions=2, resolution=mesh,
                            k_point=mp.Vector3(kx,0), force_complex_fields=True, sources=[source], geometry=geometry,
                            boundary_layers=[mp.PML(.72, direction=mp.Y)], eps_averaging=True)
        monitors = [sim.add_flux(frequency,0,1,mp.FluxRegion(center=mp.Vector3(0,z),size=mp.Vector3(PITCH,0),
                                                            direction=mp.Y)) for z in (1.29,-2.55)]
        if name == "device":
            sim.load_minus_flux_data(monitors[0], flux_reference)
        start = time.perf_counter()
        early = later/2
        sim.run(until_after_sources=early)
        first = [mp.get_fluxes(m)[0] for m in monitors]
        sim.run(until=early)
        second = [mp.get_fluxes(m)[0] for m in monitors]
        grid = sim.fields.gv
        if not np.isclose(grid.nx()/grid.a, PITCH):
            raise ValueError("Native Meep changed the physical period.")
        if name == "reference":
            flux_reference = sim.get_flux_data(monitors[0])
        fields[name] = np.array([first,second])
        record[name] = dict(shape=[int(grid.nx()), int(grid.ny())], steps=int(sim.fields.t),
                            seconds=time.perf_counter()-start, native_time_um_c=float(sim.meep_time()),
                            fluxes=fields[name].tolist())
        sim.reset_meep()
    normalized = fields["device"] * np.array([1.,-1.]) / -fields["reference"][:,0,None]
    closure = 1 - normalized.sum(axis=1)
    drift = np.abs(normalized[-1]-normalized[0])
    result = dict(protocol_sha256=sha(PROTOCOL), worker_sha256=sha(__file__), device="cpu", meep_version=mp.__version__,
                  threads=1, mesh_cells_per_um=mesh, wavelength_um=wavelength, kx_cycles_per_um=kx,
                  pitch_um=PITCH, input_angle_deg=14.5, upper_lower_flux_plane_um=[1.29,-2.55],
                  postpulse_windows_um_c=[early,later], stages=record, signed_R_T=normalized.tolist(),
                  time_drift=drift.tolist(), closure_error=closure.tolist(), time_qualified=bool(np.max(drift)<=.003),
                  closure_qualified=bool(abs(closure[-1])<=.01))
    folder.mkdir(parents=True, exist_ok=True)
    file=folder/f"r{mesh}-w{round(1000*wavelength)}-t{later}.json"
    with file.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    print(mesh,wavelength,"R/T",normalized[-1].tolist(),"drift",drift.tolist(),"closure",closure[-1], flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=int,required=True)
    parser.add_argument("--wave",type=float,required=True)
    parser.add_argument("--later",type=int,default=240)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    acquire(args.mesh,args.wave,args.later,args.output)

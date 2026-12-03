"""Measure a straight 19 µm transfer on the same Meep pin planes as the four-port device."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.calibrate_multiport import build_simulation, project, run_until_settled


def acquire(native, output, port_name):
    import meep as mp
    mp.verbosity(0)
    cfg = json.loads((native/"config.json").read_bytes())
    model, mesh = cfg["model"], cfg["resolution"]
    if model["case"] != "coupler-network-2" or mesh not in (16,20):
        raise ValueError("Use the registered full two-coupler mask metadata.")
    launched = next(i for i,p in enumerate(model["ports"]) if p["name"] == port_name)
    port = model["ports"][launched]
    terminal = next(p for p in model["ports"] if p["y"] == port["y"] and p["inward_sign"] != port["inward_sign"])
    if abs(abs(terminal["x"] - port["x"]) - 19.) > 1e-12:
        raise ValueError("Expected the two physical pins to be 19 µm apart.")
    reference = native/(port_name+"-reference.npz")
    original = json.loads((native/(port_name+"-reference.json")).read_bytes())
    if hashlib.sha256(reference.read_bytes()).hexdigest() != original["archive_sha256"]:
        raise ValueError("The historical straight launch differs from its original receipt.")
    with np.load(reference, allow_pickle=False) as archived:
        incident = archived["incident"].copy()
    output.mkdir(parents=True,exist_ok=True)
    stem=output/f"r{mesh}-{port_name}"
    if stem.with_suffix(".json").exists() or stem.with_suffix(".npz").exists():
        raise FileExistsError("The existing independent acquisition must be retained.")
    started=time.monotonic()
    sim,monitors=build_simulation(mp,model,launched,mesh,True)
    receiving=sim.add_flux(1/1.55,.04,3,mp.FluxRegion(center=mp.Vector3(terminal["x"],terminal["y"]),
                           size=mp.Vector3(0,*model["aperture"]),direction=mp.X),decimation_factor=1)

    def read():
        source=project(mp,sim,monitors[launched],port,model,port["inward_sign"],mesh)[0]
        outgoing=project(mp,sim,receiving,terminal,model,port["inward_sign"],mesh)[0]
        backward=project(mp,sim,receiving,terminal,model,-port["inward_sign"],mesh)[0]
        return np.array([source,outgoing,backward])

    try:
        stage=run_until_settled(mp,sim,monitors,model,240.,48.)
        first=read()
        sim.run(until=16.)
        late=read()
        frequency=np.asarray(mp.get_flux_freqs(receiving))
        if not np.isfinite(first).all() or not np.isfinite(late).all():
            raise ValueError("Nonfinite native straight transfer.")
        record=stem.with_suffix(".npz")
        temporary=stem.with_suffix(".pending.npz")
        np.savez_compressed(temporary,frequency_per_um=frequency,first=first,late=late,
                            original_incident=incident,pin_x_um=[port["x"],terminal["x"]])
        temporary.replace(record)
        result=dict(mesh=mesh,launch=port_name,native="Meep "+mp.__version__,device="CPU",stage=stage,
                    total_steps=int(sim.timestep()),wall_seconds=time.monotonic()-started,
                    acquisition_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    actual_config_sha256=hashlib.sha256((native/"config.json").read_bytes()).hexdigest(),
                    original_reference_sha256=original["archive_sha256"],
                    array_sha256=hashlib.sha256(record.read_bytes()).hexdigest())
        stem.with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(record,flush=True)
    finally:
        sim.reset_meep()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("port",choices=("left_upper","right_upper"))
    args=parser.parse_args()
    acquire(args.native,args.output,args.port)

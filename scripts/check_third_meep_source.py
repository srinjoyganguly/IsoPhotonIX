"""Independently identify native MPB sources by all four signed Maxwell fields before time stepping."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from measure_continuous_step import representation
from measure_vector_step_meep import CLAD,FREQ

PROTOCOL=Path("docs/verification/vector-eme-third-meep-source-protocol.json")
POLS=(mp.Ey,mp.Ez,mp.Hy,mp.Hz)
# (Ey,Ez) transform as a polar vector and (Hy,Hz) as an axial vector.
MIRROR=(np.array([-1,1,1,-1]),np.array([1,-1,-1,1]))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def joint(fields):
    e,h=fields[:2].ravel(),fields[2:].ravel()
    return np.r_[e/np.linalg.norm(e),h/np.linalg.norm(h)]/np.sqrt(2)


def external(folder,width,coords):
    side=0 if width==.5 else 1
    with np.load(folder/"arrays.npz",allow_pickle=False) as n:
        npts=n["E"].shape[-1];h=6/npts
        nodes=(np.arange(npts)-npts/2)*h;halves=nodes+h/2
        yy,zz=np.meshgrid(coords,coords,indexing="ij");points=np.stack([yy,zz],axis=-1)
        fields=[]
        for mode in range(3):
            signed=[*n["E"][side,mode,1:],*n["H"][side,mode,1:]]
            field=np.array([RegularGridInterpolator(axes,v)(points) for axes,v in
                          zip(((halves,nodes),(nodes,halves),(nodes,halves),(halves,nodes)),signed)])
            fields.append(field)
    return np.array(fields)


def scan(archive, recovered, raw, width):
    coords=np.arange(-50,51)/20
    groups=[external(p,width,coords) for p in (archive,recovered)]
    references=[[joint(f) for f in group] for group in groups]
    parity=[]
    for axis,factors in enumerate(MIRROR):
        reflected=np.flip(groups[0][2],axis=1+axis)*factors[:,None,None]
        parity.append(float(np.vdot(references[0][2],joint(reflected)).real))
    if min(abs(x) for x in parity)<.95:
        raise ValueError("Native third port has ambiguous spatial parity.")
    sy,sz=[1 if q>0 else -1 for q in parity]
    sector=(mp.EVEN_Y if sy==1 else mp.ODD_Y)+(mp.EVEN_Z if sz==1 else mp.ODD_Z)
    sim=mp.Simulation(cell_size=mp.Vector3(6,6,6),resolution=24,Courant=.5,k_point=mp.Vector3(),
            symmetries=[mp.Mirror(mp.Y,phase=sy),mp.Mirror(mp.Z,phase=sz)],
            boundary_layers=[mp.PML(.625,direction=mp.X),mp.PML(.5,direction=mp.Y),mp.PML(.5,direction=mp.Z)],
            default_material=mp.Medium(epsilon=CLAD),eps_averaging=True,**representation("binary-function",(width,width)))
    volume=mp.Volume(center=mp.Vector3(-1.875),size=mp.Vector3(0,5,5))
    folder=raw/f"w{round(width*1000)}";folder.mkdir(exist_ok=True,parents=True)
    binding=dict(protocol=digest(PROTOCOL),script=digest(Path(__file__)),
                 EME_reference=[digest(p/"arrays.npz") for p in (archive,recovered)],
                 geometry_source=digest(Path("scripts/measure_continuous_step.py")),meep=mp.__version__,width_um=width)
    receipt=folder/"source.json";fields=folder/"native-source.npz"
    if receipt.exists():
        stamp=json.loads(receipt.read_bytes())
        if binding!=stamp["sources"] or digest(fields)!=stamp["fields_sha256"]:raise ValueError("Native Meep source identity changed.")
        return stamp
    native=[];candidates=[];start=perf_counter()
    try:
        sim.init_sim()
        for band in (1,2):
            eigen=sim.get_eigenmode(FREQ,mp.X,volume,band,mp.Vector3(),match_frequency=True,
                                    parity=sector,resolution=48,eigensolver_tol=1e-12)
            sampled=np.asarray([[[eigen.amplitude(mp.Vector3(-1.875,y,z),component) for z in coords] for y in coords] for component in POLS])
            native.append(sampled)
            f=joint(sampled)
            signed=[[np.vdot(r,f) for r in group] for group in references]
            candidates.append(dict(band=band,group_velocity=float(eigen.group_velocity),frequency=float(eigen.freq),
                 real_n=float(eigen.k.x)/FREQ,overlap=[[float(abs(x)) for x in group] for group in signed],
                 field_gauge_angles_rad=[[float(np.angle(x)) for x in group] for group in signed]))
    finally:sim.reset_meep()
    np.savez_compressed(fields,y_um=coords,z_um=coords,Ey_Ez_Hy_Hz=np.array(native))
    for i,case in enumerate(candidates):
        gates=[]
        for j,overlap in enumerate(case["overlap"]):
            margin=overlap[2]-max(max(overlap[:2]),candidates[1-i]["overlap"][j][2])
            gates.append(dict(matched=overlap[2]>=.95,unique=margin>=.05,margin=margin))
        case["field_controls"]=gates
        case["admitted"]=all(x["matched"] and x["unique"] for x in gates) and case["group_velocity"]>0 and abs(case["frequency"]/FREQ-1)<=1e-5 and case["real_n"]>float(np.sqrt(CLAD))
    result=dict(sources=binding,window_um=6.,source_aperture_um=5.,reference_positions_um=[-1.25,-1.,1.,1.25],
                measured_mirror_expectations=parity,mirror_signs=[sy,sz],candidates=candidates,
                fields_sha256=digest(fields),actual_cpu_wall_s=perf_counter()-start)
    receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("reference","recovered","raw","receipt"):parser.add_argument(n,type=Path)
    parser.add_argument("--width",type=float,choices=(.46,.5),required=True)
    args=parser.parse_args();mp.verbosity(0)
    result=scan(args.reference,args.recovered,args.raw,args.width)
    args.receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

"""Additional spatial refinement and constitutive sampling of the registered dielectric slab."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import importlib.util


ROOT=Path(__file__).resolve().parents[1]
REGISTERED='8e0031fd6f3bcc05c8f2b141b218efed16016b9fa88aa551b2b6d3cd8f145acd'


def run(state):
    import numpy as np
    import meep as mp
    mp.verbosity(0)
    frozen=state/'runtime-snapshot';sys.path.insert(0,str(frozen))
    protocol=ROOT/'docs/verification/uniaxial-refinement-protocol.json'
    if hashlib.sha256(protocol.read_bytes()).hexdigest()!=REGISTERED:raise ValueError('Refinement protocol changed.')
    original=frozen/'docs/verification/uniaxial-material-protocol.json'
    driver=frozen/'scripts/measure_uniaxial_slab.py'
    if hashlib.sha256(driver.read_bytes()).hexdigest()!=json.loads((state/'inputs.json').read_bytes())['slab_driver_sha256']:
        raise ValueError('Native slab driver changed.')
    spec=importlib.util.spec_from_file_location('frozen_measure',driver)
    impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
    cfg=json.loads(original.read_bytes());supp=json.loads(protocol.read_bytes())
    case=next(row for row in cfg['slab']['cases'] if row['name']=='aligned')
    parent=state/'slab-refined';parent.mkdir(exist_ok=True)
    for res in cfg['slab']['meshes_cells_per_um']+supp['meshes_cells_per_um']:
        path=parent/f'aligned-constitutive-r{res}.npz'
        sig=f'{REGISTERED}/sampling/{res}'
        if path.exists():
            with np.load(path,allow_pickle=False) as record:
                if record['run_signature'].item()!=sig:raise ValueError('Constitutive sampling inputs changed.')
            continue
        media=impl.native_medium(mp,impl.frozen_material(case))
        period=2/res
        sim=mp.Simulation(cell_size=mp.Vector3(period,period,impl.LENGTH),dimensions=3,resolution=res,Courant=.5,
            k_point=mp.Vector3(),eps_averaging=False,boundary_layers=[mp.PML(impl.PML,direction=mp.Z)],
            geometry=[mp.Block(size=mp.Vector3(mp.inf,mp.inf,1.),material=media)])
        try:
            sim.init_sim()
            j=np.arange(-res//2-3,res//2+4);coords=j/res
            profiles=np.array([[sim.fields.get_chi1inv(c,d,mp.vec(0.,0.,float(z))) for z in coords]
                        for c,d in ((mp.Ex,mp.X),(mp.Ey,mp.Y),(mp.Ez,mp.Z))])
            if np.max(abs(profiles.imag))>1e-12:raise ValueError('Unexpected imaginary constitutive term.')
            inv_bulk=np.array([.25,1/2.25,1/2.25])
            occupancy=(1.-profiles.real)/(1.-inv_bulk[:,None])
            impl.write_checkpoint(path,dict(run_signature=sig,z_um=coords,inverse_epsilon=profiles.real,
                integrated_bulk_fraction_um=occupancy.sum(axis=1)/res,bulk_inverse=inv_bulk))
        finally:sim.reset_meep()
    for res in supp['meshes_cells_per_um']:
        for pol in (0,1):
            group=parent/f'r{res}'/('Ex','Ey')[pol];group.mkdir(parents=True,exist_ok=True)
            ref_file=group/'vacuum.npz'
            sig=f'{REGISTERED}/field/{res}/{pol}/vacuum'
            if ref_file.exists():incident=impl.validate_checkpoint(ref_file,sig,True)
            else:
                result,incident=impl.measure(cfg,None,res,pol)
                impl.write_checkpoint(ref_file,dict(**result,flux_e=incident.E,flux_h=incident.H,run_signature=sig))
            for case in cfg['slab']['cases']:
                name=case['name'];target=group/(name+'.npz');sig=f'{REGISTERED}/field/{res}/{pol}/{name}'
                if target.exists():
                    impl.validate_checkpoint(target,sig,False);continue
                result,_=impl.measure(cfg,impl.frozen_material(case),res,pol,incident)
                impl.write_checkpoint(target,dict(**result,run_signature=sig))
                print(res,('Ex','Ey')[pol],name,round(result['wall_seconds'],2),flush=True)
    settings=json.loads((state/'slab/settings.json').read_bytes())
    settings.update(supplement_sha256=REGISTERED,driver_sha256=hashlib.sha256(driver.read_bytes()).hexdigest())
    dest=parent/'settings.json';text=json.dumps(settings,indent=2)+'\n'
    if dest.exists():
        if dest.read_text()!=text:raise ValueError('Refinement settings changed.')
    else:
        with dest.open('x') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path)
    args=p.parse_args();run(args.state.resolve())

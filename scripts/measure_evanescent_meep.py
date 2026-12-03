"""Acquire two timed Meep field windows and signed flux on six independent observation planes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import meep as mp
import numpy as np

PROTOCOL=Path('docs/verification/fdfd-evanescent-meep-protocol.json')
PLANES=(-.9,-.65,-.4,.4,.65,.9)
PERIOD=.8
WAVE=1.55
HIGH=2.25
BETA=2*np.pi/WAVE*HIGH*math.sin(math.radians(41))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(root,kind,resolution,orientation='periodic'):
    if orientation not in ('periodic','forward','mirrored'):
        raise ValueError('Unknown axial coordinate convention.')
    explicit = orientation != 'periodic'
    sign = -1 if orientation == 'mirrored' else 1
    folder=root/f"{kind}-{resolution}";folder.mkdir(exist_ok=True)
    path=folder/'arrays.npz';receipt=folder/'metadata.json'
    if receipt.exists():
        meta=json.loads(receipt.read_bytes())
        if meta['sha256']!=sha(path) or meta['protocol_sha256']!=sha(PROTOCOL) or meta['source_sha256']!=sha(Path(__file__)):
            raise ValueError('Incompatible previous Meep capture.')
        return meta
    if path.exists():raise ValueError('Incomplete capture exists. Preserve it and use a fresh attempt.')
    mp.verbosity(0)
    layer=[]
    if kind=='TIR':
        depth=(5. if explicit else 4.)-.115
        layer=[mp.Block(center=mp.Vector3(0,sign*(.115+depth/2)),size=mp.Vector3(mp.inf,depth,mp.inf),material=mp.Medium(index=1.))]
    elif kind=='tunnelling':
        layer=[mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,.23,mp.inf),material=mp.Medium(index=1.))]
    elif kind!='reference':raise ValueError('Unknown dielectric stack.')
    source=mp.Source(mp.GaussianSource(1/WAVE,fwidth=.2/WAVE,cutoff=4),
        component=mp.Ez,center=mp.Vector3(0,-sign*2.35),size=mp.Vector3(PERIOD),
        amp_func=lambda p: np.exp(1j*BETA*p.x))
    sim=mp.Simulation(cell_size=mp.Vector3(PERIOD,8),dimensions=2,resolution=resolution,
        boundary_layers=[mp.PML(.8,direction=mp.Y)],k_point=mp.Vector3(BETA/(2*np.pi)),
        ensure_periodicity=not explicit,geometry=layer,default_material=mp.Medium(index=HIGH),sources=[source],Courant=.5,force_complex_fields=True)
    if explicit:
        for face in (mp.Low,mp.High):
            sim.set_boundary(face,mp.Y,mp.Metallic)
    monitors=[];fluxes=[]
    for y in PLANES:
        plane=mp.Vector3(0,sign*y);size=mp.Vector3(PERIOD)
        monitors.append(sim.add_dft_fields([mp.Ez,mp.Hx],1/WAVE,0,1,center=plane,size=size,yee_grid=False))
        fluxes.append(sim.add_flux(1/WAVE,0,1,mp.FluxRegion(center=plane,size=size,direction=mp.Y)))
    values={};windows=[];start=time.monotonic()
    sim.init_sim()
    coords=-4+(np.arange(8*resolution)+.5)/resolution
    yy=coords[(abs(coords-.115)>1.25/resolution)&(abs(coords+.115)>1.25/resolution)]
    expected=np.full(yy.shape,HIGH**2)
    if kind=='TIR':expected[yy>.115]=1.
    if kind=='tunnelling':expected[abs(yy)<.115]=1.
    actual=np.asarray([sim.get_epsilon_point(mp.Vector3(0,sign*y)).real for y in yy])
    mismatch=abs(expected-actual)>1e-8
    failed_coordinates=[[float(y),float(e),float(v)] for y,e,v in zip(yy[mismatch],expected[mismatch],actual[mismatch])]
    samples={str(y):float(sim.get_epsilon_point(mp.Vector3(0,sign*y)).real) for y in (-3.95,-3.75,-3.55)}
    values['bulk_y_um']=yy;values['bulk_epsilon']=actual
    if explicit:
        from scripts.measure_tir_termination import native_ez_axis
        native = native_ez_axis(sim,kind,sign,resolution)
        values['owned_ez_y_um'],values['owned_ez_inverse_epsilon'] = native['y'],native['inverse']
    for index,post in enumerate((45,85)):
        if index==0:sim.run(until_after_sources=post)
        else:sim.run(until=40)
        for j,m in enumerate(monitors):
            x,y,_,w=sim.get_array_metadata(dft_cell=m)
            for key,v in [('x',x),('y',sign*y),('w',w),('E',sim.get_dft_array(m,mp.Ez,0)),('H',sign*sim.get_dft_array(m,mp.Hx,0))]:
                values[f'window{index}_plane{j}_{key}']=np.asarray(v).ravel()
        values[f'window{index}_flux']=sign*np.array([mp.get_fluxes(f)[0] for f in fluxes])
        windows.append({'time_um_c':sim.meep_time(),'steps':int(sim.fields.t),'wall_seconds':time.monotonic()-start})
    np.savez_compressed(path,**values)
    meta={'case':kind,'resolution':resolution,'meep_version':mp.__version__,'solver':'Meep CPU','sha256':sha(path),
        'protocol_sha256':sha(PROTOCOL),'source_sha256':sha(Path(__file__)),'windows':windows,
        'cpu_wall_s':windows[-1]['wall_seconds'],'cells':[round(resolution*PERIOD),8*resolution],
        'actual_dt_um_c':sim.fields.dt,'plane_positions_um':list(PLANES),'unchanged_front_PML_epsilon':samples,
        'bulk_gate':not bool(np.any(mismatch)),'bulk_errors_y_expected_measured':failed_coordinates,
        'checked_bulk_locations':len(yy),'maximum_bulk_epsilon_error':float(np.max(abs(expected-actual))),
        'boundary_protocol_sha256':sha(Path('docs/verification/fdfd-evanescent-meep-boundary-protocol.json'))}
    if explicit:
        meta.update(orientation=orientation,owned_ez_bulk_samples=len(native['y']),
                    max_owned_ez_inverse_epsilon_error=native['error'],termination_protocol_sha256=sha(
                    Path('docs/verification/tir-oriented-termination-protocol.json')))
    sim.reset_meep();receipt.write_text(json.dumps(meta,indent=2)+'\n')
    print('complete',kind,resolution,round(meta['cpu_wall_s'],3),flush=True)
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    d=p.parse_args().data;d.mkdir(parents=True,exist_ok=True)
    for mesh in (40,80):
        for case in ('reference','TIR','tunnelling'):collect(d,case,mesh)

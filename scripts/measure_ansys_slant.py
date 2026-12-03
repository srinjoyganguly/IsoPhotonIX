"""Independent Meep measurements of two source-filed slanted dielectric gratings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import meep as mp
import numpy as np


def experiment(protocol, case, mesh, windows):
    period=protocol['period_um']
    wavelength=protocol['wavelength_um']
    n_air=protocol['index_top']
    n_sub=protocol['index_bottom']
    resolution=mesh/period
    span=round(2.5*resolution)/resolution
    dx=1/resolution
    thickness=case['height_um']
    front=-thickness/2
    rear=thickness/2
    source_y=round(-.78/dx)*dx
    left=round(-.48/dx)*dx
    right=round(.48/dx)*dx
    frequency=1/wavelength
    modes=np.arange(-1,2)
    kx=2*np.pi*modes/period
    k0=2*np.pi*frequency
    q_air=np.sqrt((n_air**2-(kx/k0)**2).astype(complex))
    q_sub=np.sqrt((n_sub**2-(kx/k0)**2).astype(complex))
    air,substrate=mp.Medium(index=n_air),mp.Medium(index=n_sub)
    dx_at_top=thickness*math.tan(math.radians(case['slant_deg']))
    width=case['fill']*period
    base=-period/2
    # Native Meep depth increases down the stack. The slant displacement
    # is toward positive physical x at the upper face.
    solids=[mp.Block(center=mp.Vector3(0,(rear+span/2)/2),size=mp.Vector3(mp.inf,span/2-rear,mp.inf),material=substrate)]
    for offset in (-period,0.,period):
        bottom=base+offset
        top=bottom+dx_at_top
        vs=[mp.Vector3(bottom,rear),mp.Vector3(bottom+width,rear),mp.Vector3(top+width,front),mp.Vector3(top,front)]
        solids.append(mp.Prism(vs,height=mp.inf,axis=mp.Vector3(0,0,1),material=substrate))
    values={}
    stages={}
    started=time.perf_counter()
    for stage in ('air-reference','slanted-device'):
        sim=mp.Simulation(cell_size=mp.Vector3(period,span),dimensions=2,k_point=mp.Vector3(),
            geometry=solids if stage=='slanted-device' else [],default_material=air,
            boundary_layers=[mp.PML(.35,direction=mp.Y)],
            sources=[mp.Source(mp.GaussianSource(frequency=frequency,fwidth=frequency*.22,cutoff=6),
                               mp.Ez,center=mp.Vector3(0,source_y),size=mp.Vector3(period,0))],resolution=resolution)
        points=[mp.Vector3(0,y) for y in (left,right)]
        dft=[sim.add_dft_fields([mp.Ez,mp.Hx],[frequency],center=p,size=mp.Vector3(period,0),decimation_factor=1) for p in points]
        flux=[sim.add_flux([frequency],mp.FluxRegion(center=p,size=mp.Vector3(period,0),direction=mp.Y)) for p in points]
        sim.init_sim()
        grid=sim.fields.gv
        if grid.nx()!=mesh or abs(grid.nx()/grid.a-period)>1e-12:
            raise ValueError('Native lateral period is different from the filed device.')
        if stage=='slanted-device':
            sim.load_minus_flux_data(flux[0],reference_flux)
        def harmonics():
            planes=[]
            for monitor in dft:
                locations,_,_,weights=sim.get_array_metadata(dft_cell=monitor)
                weights=np.ravel(weights)
                basis=np.exp(-1j*np.outer(kx,np.ravel(locations)))
                planes.append(np.stack([basis@(np.ravel(sim.get_dft_array(monitor,component,0))*weights)/sum(weights)
                                        for component in (mp.Ez,mp.Hx)]))
            return np.stack(planes)
        start=time.perf_counter()
        sim.run(until_after_sources=windows[0])
        early=harmonics()
        sim.run(until=windows[1])
        fields=harmonics()
        if stage=='air-reference':
            reference_flux=sim.get_flux_data(flux[0])
        measured_flux=np.array([mp.get_fluxes(f)[0] for f in flux])
        values[stage]=(fields,measured_flux)
        stages[stage]={'elapsed_s':time.perf_counter()-start,'timesteps':int(sim.fields.t),
                       'actual_time_um_c':sim.meep_time(),'physical_cells':[grid.nx(),grid.ny()],
                       'dft_drift':float(np.max(abs(fields-early))/np.max(abs(fields)))}
        sim.reset_meep()
    reference,flux0=values['air-reference']
    device,flux1=values['slanted-device']
    def decompose(pair,q):
        electric,magnetic=pair
        return .5*(electric+magnetic/q),.5*(electric-magnetic/q)
    inc,reverse=decompose(reference[0],q_air)
    _,returning=decompose(device[0],q_air)
    transmitted,spurious=decompose(device[1],q_sub)
    incident=inc[1]
    r=(returning-reverse)/incident*np.exp(-1j*k0*(n_air+q_air)*(front-left))
    t=transmitted/incident*np.exp(-1j*k0*(n_air*(front-left)+q_sub*(right-rear)))
    power_r=q_air.real/n_air*abs(r)**2
    power_t=q_sub.real/n_air*abs(t)**2
    specular_return=-flux1[0]/flux0[0]
    transmission=flux1[1]/flux0[0]
    return {'schema':'isophotonix-independent-ansys-slant-native','case':case,'period_um':period,
        'wavelength_um':wavelength,'cells_per_period':mesh,'resolution_per_um':resolution,
        'source_and_planes_um':dict(source=source_y,left=left,front=front,rear=rear,right=right),
        'windows_um_c':windows,'stages':stages,'procedure_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_version':mp.__version__,'device':'Meep CPU','configured_subpixel_averaging':True,
        'orders':modes.tolist(),'r_real':r.real.tolist(),'r_imag':r.imag.tolist(),'t_real':t.real.tolist(),'t_imag':t.imag.tolist(),
        'order_R':power_r.tolist(),'order_T':power_t.tolist(),'flux_R':specular_return,'flux_T':transmission,
        'lossless_flux_error':float(abs(1-specular_return-transmission)),'max_final_dft_drift':max(v['dft_drift'] for v in stages.values()),
        'spurious_backward_rear_amplitude':np.abs(spurious/incident).tolist(),'calibration_reverse_ratio':float(abs(reverse[1]/incident)),
        'complex_receiver':{'layout':'stage, (input/output) plane, Ez/Hx, signed order',
                            'real':[reference.real.tolist(),device.real.tolist()],'imag':[reference.imag.tolist(),device.imag.tolist()]},
        'elapsed_wall_s':time.perf_counter()-started}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--case',choices=('initial','optimized'),required=True)
    parser.add_argument('--meshes',nargs='+',type=int,default=(64,128,256))
    parser.add_argument('--windows',type=int,nargs=2,default=(80,20))
    a=parser.parse_args()
    protocol=json.loads(a.protocol.read_bytes())
    case=next(row for row in protocol['cases'] if row['id']==a.case)
    a.data.mkdir(parents=True,exist_ok=True)
    mp.verbosity(0)
    for mesh in a.meshes:
        dest=a.data/f'{a.case}-{mesh}-{a.windows[0]}-{a.windows[1]}.json'
        if dest.exists():
            existing=json.loads(dest.read_bytes())
            if existing['procedure_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() or existing['protocol_sha256']!=hashlib.sha256(a.protocol.read_bytes()).hexdigest():
                raise ValueError('Previously saved study belongs to different numerical software or protocol.')
            continue
        measured=experiment(protocol,case,mesh,a.windows)
        measured['protocol_sha256']=hashlib.sha256(a.protocol.read_bytes()).hexdigest()
        temp=dest.with_suffix('.pending')
        with temp.open('x') as f:
            json.dump(measured,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp,dest)
        print(dest,'T(-1)',measured['order_T'][0],'flux residual',measured['lossless_flux_error'],flush=True)

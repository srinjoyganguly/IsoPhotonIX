"""Periodic two-dimensional TE grating time-domain reference using the registered native Meep CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import meep as mp
import numpy as np


def run(case, n, wavelengths, directory, window, extension, protocol_hash):
    start = time.perf_counter()
    period = case['period_um']
    resolution = n/period
    dx = 1/resolution
    span = round(6.4*resolution)/resolution
    y0 = -(case['etch_um']+case['residual_um'])/2
    rear = -y0
    media = [mp.Medium(index=case[k]) for k in ('top_index','ridge_index','groove_index','bottom_index')]
    host, ridge, groove, rear_host = media
    if case['top_index'] != case['bottom_index'] or case['top_index'] != case['groove_index']:
        raise ValueError('The native control assumes one common surrounding dielectric.')
    source_at, left, right = [-round(v*resolution)/resolution for v in (2.05,1.10,-1.10)]
    freqs = 1/np.asarray(wavelengths)
    half_order = int(np.floor(case['top_index']*period/min(wavelengths)))
    orders = np.arange(-half_order, half_order+1)
    stages = {}
    flux_reference = None
    result = {}
    for name in ('reference','device'):
        shapes = []
        if name == 'device':
            shapes.append(mp.Block(center=mp.Vector3(0,y0+case['etch_um']/2),
                          size=mp.Vector3(period*case['fill'],case['etch_um'],mp.inf),material=ridge))
            if case['residual_um']:
                shapes.append(mp.Block(center=mp.Vector3(0,rear-case['residual_um']/2),
                              size=mp.Vector3(mp.inf,case['residual_um'],mp.inf),material=ridge))
        pulse = mp.GaussianSource(float(np.mean(freqs)),fwidth=.18,cutoff=6)
        sim = mp.Simulation(cell_size=mp.Vector3(period,span),
            geometry=shapes, default_material=host, boundary_layers=[mp.PML(.8,direction=mp.Y)],
            resolution=resolution, k_point=mp.Vector3(), sources=[mp.Source(pulse,mp.Ez,
            center=mp.Vector3(0,source_at),size=mp.Vector3(period,0))],dimensions=2)
        # DFT and flux use independent native monitors. Flux reference subtraction happens only on the left.
        dft = [sim.add_dft_fields([mp.Ez,mp.Hx],freqs.tolist(),center=mp.Vector3(0,y),size=mp.Vector3(period,0),
                                  decimation_factor=1) for y in (left,right)]
        flux = [sim.add_flux(freqs.tolist(),mp.FluxRegion(center=mp.Vector3(0,y),size=mp.Vector3(period,0),
                    direction=mp.Y),decimation_factor=1) for y in (left,right)]
        sim.init_sim()
        grid=sim.fields.gv
        if grid.nx()!=n or not np.isclose(grid.nx()/grid.a,period,rtol=0,atol=1e-12):
            raise ValueError('Applied periodic grid differs from its registered period.')
        if name=='device':
            sim.load_minus_flux_data(flux[0],flux_reference)
        def components():
            output=[]
            for monitor in dft:
                x,_,_,weights = sim.get_array_metadata(dft_cell=monitor)
                weights=np.asarray(weights).reshape(-1)
                x=np.asarray(x).reshape(-1)
                if len(x)!=len(weights):
                    raise ValueError('Physical quadrature coordinates disagree.')
                harmonics=np.exp(-2j*np.pi*orders[:,None]*x[None,:]/period)
                components_at_plane=[]
                for comp in (mp.Ez,mp.Hx):
                    values=np.stack([np.ravel(sim.get_dft_array(monitor,comp,i)) for i in range(len(freqs))])
                    components_at_plane.append((values*weights)@harmonics.T/np.sum(weights))
                output.append(np.stack(components_at_plane))
            return np.stack(output)
        t0=time.perf_counter()
        sim.run(until_after_sources=window)
        before=components()
        sim.run(until=extension)
        fields=components()
        if name=='reference':
            flux_reference=sim.get_flux_data(flux[0])
        drift=np.max(np.max(abs(fields-before),axis=(0,3))/np.maximum(np.max(abs(fields),axis=(0,3)),1e-30),axis=0)
        stage={'wall_s':time.perf_counter()-t0,'time_steps':int(sim.fields.t),
               'time_um_c':float(sim.meep_time()),'dft_drift':drift.tolist()}
        result[name]={'fields':fields,'flux':np.asarray([mp.get_fluxes(q) for q in flux])}
        stages[name]=stage
        applied_period=float(grid.nx()/grid.a)
        sim.reset_meep()
    a,b=result['reference'],result['device']
    central=int(np.flatnonzero(orders==0)[0])
    k0=2*np.pi*freqs
    k=k0*case['top_index']
    ky=np.sqrt((k[:,None]**2-(2*np.pi*orders[None,:]/period)**2).astype(complex))
    q=ky/k0[:,None]
    if np.min(abs(q)) < 1e-6:
        raise ValueError('The temporal reference does not qualify a grazing diffraction mode.')
    def waves(stage,side):
        electric,magnetic=stage['fields'][side]
        return .5*(electric+magnetic/q),.5*(electric-magnetic/q)
    incident_forward,incident_backward=waves(a,0)
    incoming=incident_forward[:,central]
    if min(abs(incoming)) < max(abs(incoming))*1e-3:
        raise RuntimeError('Inadequate incident field at one or more native wavelengths.')
    _,returning=waves(b,0)
    transmitted,back_rear=waves(b,1)
    phase_r=np.exp(-1j*(k[:,None]+ky)*(y0-left))
    phase_t=np.exp(-1j*(k[:,None]*(y0-left)+ky*(right-rear)))
    r=(returning-incident_backward)/incoming[:,None]*phase_r
    t=transmitted/incoming[:,None]*phase_t
    incident_e=a['fields'][0,0,:,central]
    r_e=(b['fields'][0,0]-a['fields'][0,0])/incident_e[:,None]*phase_r
    t_e=b['fields'][1,0]/incident_e[:,None]*phase_t
    weight=ky.real/k[:,None]
    power_r=weight*abs(r)**2
    power_t=weight*abs(t)**2
    flux_r=-b['flux'][0]/a['flux'][0]
    flux_t=b['flux'][1]/a['flux'][0]
    output={'case':case['id'], 'cells_per_period':n,'cells_per_um':resolution,'grid_xy':[n,round(span*resolution)],
            'meep_version':mp.__version__,'device':'CPU','actual_period_um':applied_period,
            'settling_windows_um_c':[window,extension],'protocol_sha256':protocol_hash,
            'physical_planes_um':{'source':source_at,'incident_monitor':left,'front':y0,'rear':rear,'transmission_monitor':right},
            'orders':orders.tolist(),'wavelength_um':list(wavelengths),'r_real':r.real.tolist(),'r_imag':r.imag.tolist(),
            't_real':t.real.tolist(),'t_imag':t.imag.tolist(),'order_R':power_r.tolist(),'order_T':power_t.tolist(),
            'flux_R':flux_r.tolist(),'flux_T':flux_t.tolist(),'stages':stages,
            'total_wall_s':time.perf_counter()-start,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output['receiver']='Periodic native complex Ez/Hx Fourier coefficients with signed directional decomposition.'
    output['electric_only_comparison']={'r_real':r_e.real.tolist(),'r_imag':r_e.imag.tolist(),
                                          't_real':t_e.real.tolist(),'t_imag':t_e.imag.tolist()}
    output['reference_backward_to_forward']=np.abs(incident_backward[:,central]/incoming).tolist()
    output['rear_backward_amplitudes']=np.abs(back_rear/incoming[:,None]).tolist()
    output['native_modal_fields']={stage:{'real':values['fields'].real.tolist(),'imag':values['fields'].imag.tolist()}
                                   for stage,values in result.items()}
    output['fields_order']='plane [left,right], component [Ez,Hx], wavelength, Fourier order'
    path = directory/f"{case['id']}-nx{n}.json"
    temporary = path.with_suffix('.pending')
    with temporary.open('x') as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary,path)
    print(path,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('protocol',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--meshes',nargs='+',type=int,default=[16,32,64])
    p.add_argument('--cases',nargs='+')
    p.add_argument('--window',type=int,default=160)
    p.add_argument('--extension',type=int,default=40)
    args=p.parse_args()
    if min(args.window,args.extension) < 1:
        p.error('Use positive time windows.')
    protocol=json.loads(args.protocol.read_bytes())
    args.output.mkdir(exist_ok=True,parents=True)
    mp.verbosity(0)
    protocol_hash=hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    for case in protocol['cases']:
        if args.cases and case['id'] not in args.cases:
            continue
        for n in args.meshes:
            destination=args.output/f"{case['id']}-nx{n}.json"
            if destination.is_file():
                cached=json.loads(destination.read_bytes())
                if (cached['implementation_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() or
                    cached.get('protocol_sha256')!=protocol_hash or cached.get('settling_windows_um_c')!=[args.window,args.extension]):
                    raise ValueError('Existing result used different numerical source. Choose a new study directory.')
                continue
            run(case,n,protocol['wavelength_um'],args.output,args.window,args.extension,protocol_hash)


if __name__=='__main__':
    main()


"""Independent two-dimensional Maxwell measurement of the invariant TE coupon."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

WAVES = np.array([1.5, 1.525, 1.55, 1.575, 1.6])
FREQUENCIES = 1 / WAVES
FACES = ('left', 'right', 'up', 'down')
PROTOCOL = Path('docs/verification/grating-xz-meep-protocol.json')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def point(mp, x, z):
    return mp.Vector3(x - 2.5, z + .5)


def geometry(mp, state):
    if state not in ('ridge', 'film', 'pattern'):
        raise ValueError('Unknown coupon geometry.')
    si, oxide = mp.Medium(index=3.47), mp.Medium(index=1.44)
    def block(x0, x1, z0, z1, material):
        return mp.Block(center=point(mp, (x0+x1)/2, (z0+z1)/2),
                        size=mp.Vector3(x1-x0, z1-z0, mp.inf), material=material)
    pieces = [block(-4, 9, -4, -2, si), block(-4, 9, -2, .68, oxide),
              block(-4, 9, 0, .26 if state == 'ridge' else .10, si)]
    if state == 'pattern':
        pieces.append(block(-4, 0, .10, .26, si))
        for n in range(8):
            x0 = n * .620
            pieces.append(block(x0, x0+.496, .10, .26, si))
    return pieces


def basis(mp, sim, mesh, apertures, fields):
    profiles = []
    for volume, monitor in zip(apertures, fields):
        xx, yy, _, weight = sim.get_array_metadata(dft_cell=monitor)
        weights = np.asarray(weight).ravel()
        x = volume.center.x
        if abs(np.sum(weights)-2.5) > 1.e-8 or len(yy) != len(weights):
            raise ValueError('Measured aperture cubature differs from the physical 2.5 um.')
        electric, magnetic, index, edge, peak, velocity = [], [], [], [], [], []
        points = [mp.Vector3(x, z) for z in yy]
        for f in FREQUENCIES:
            mode = sim.get_eigenmode(float(f), mp.X, volume, 1, mp.Vector3(),
                                     parity=mp.ODD_Z, resolution=mesh, eigensolver_tol=1.e-11)
            e = np.array([mode.amplitude(p, mp.Ez) for p in points])
            h = np.array([mode.amplitude(p, mp.Hy) for p in points])
            loc = int(np.argmax(abs(e)))
            gauge = e[loc]/abs(e[loc])
            e, h = e/gauge, h/gauge
            power = -.5 * np.sum(weights * np.real(e*h.conj()))
            if power <= 0 or mode.group_velocity <= 0:
                raise ValueError('The selected band does not propagate along +x.')
            electric.append(e/np.sqrt(power))
            magnetic.append(h/np.sqrt(power))
            index.append(float(mode.k.x/f)); velocity.append(float(mode.group_velocity))
            energy = weights*abs(e)**2; edge.append(float((energy[:2].sum()+energy[-2:].sum())/energy.sum()))
            peak.append(float(yy[loc]-.5))
        profiles.append(dict(e=np.array(electric), h=np.array(magnetic), weights=weights,
                             z=np.asarray(yy)-.5, neff=index, edge=edge, peak=peak, vgrp=velocity,
                             native_x_um=np.asarray(xx)+2.5))
    return profiles


def gauge_projection(electric, magnetic, e, h, weights):
    forward = -.25*np.sum(weights*(electric*h.conj()+magnetic*e.conj()), axis=-1)
    back = -.25*np.sum(weights*(electric*h-magnetic*e), axis=-1)
    return np.stack((forward, back), axis=-1)


def stage(state, mesh, scale, data):
    import meep as mp
    if mesh not in (40, 60) or scale not in (1, 2):
        raise ValueError('Outside the registered Meep comparison.')
    if os.environ.get('OMP_NUM_THREADS') != '1':
        raise RuntimeError('This comparison is allocated one CPU thread.')
    mp.verbosity(0)
    name = f'{state}-r{mesh}-t{scale}'
    file = data/(name+'.npz'); record = file.with_suffix('.json')
    identities = {str(PROTOCOL):sha(PROTOCOL), 'scripts/measure_grating_xz_meep.py':sha(__file__)}
    if record.exists():
        old = json.loads(record.read_bytes())
        if old['sources'] != identities or sha(file) != old['raw_sha256']:
            raise ValueError('The completed acquisition differs from this experiment.')
        return old
    if file.exists():
        raise ValueError('Native data exist without a receipt.')
    data.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pulse = mp.GaussianSource(frequency=1/1.55, width=1/.14, cutoff=6)
    aperture = mp.Vector3(0, 2.5)
    src = mp.EigenModeSource(pulse, center=point(mp, -1.5, 0), size=aperture,
                             eig_band=1, eig_match_freq=True, eig_parity=mp.ODD_Z, direction=mp.X,
                             eig_resolution=mesh, eig_tolerance=1.e-11)
    sim = mp.Simulation(cell_size=mp.Vector3(11, 6), resolution=mesh, dimensions=2, eps_averaging=True,
                        boundary_layers=[mp.PML(.75)], geometry=geometry(mp,state), sources=[src])
    regions = [mp.Volume(center=point(mp,x,0),size=aperture) for x in (-1,6)]
    def region(v):
        return dict(center=v.center, size=v.size)
    modes = [sim.add_mode_monitor(FREQUENCIES.tolist(),mp.ModeRegion(**region(v)),decimation_factor=1) for v in regions]
    fields = [sim.add_dft_fields([mp.Ez,mp.Hy],FREQUENCIES.tolist(),**region(v),
                                 yee_grid=False,decimation_factor=1) for v in regions]
    x0,x1,z0,z1 = -1,6,-2.4875,1.2625
    planes = [(x0,(z0+z1)/2,0,z1-z0,mp.X),(x1,(z0+z1)/2,0,z1-z0,mp.X),
              ((x0+x1)/2,z1,x1-x0,0,mp.Y),((x0+x1)/2,z0,x1-x0,0,mp.Y)]
    fluxes = [sim.add_flux(FREQUENCIES.tolist(),mp.FluxRegion(center=point(mp,x,z),size=mp.Vector3(dx,dz),
                   direction=axis),decimation_factor=1) for x,z,dx,dz,axis in planes]
    sim.init_sim(); init = time.monotonic()-start
    profiles = basis(mp,sim,mesh,regions,fields)
    if any(not np.allclose(mp.get_flux_freqs(q), FREQUENCIES,rtol=1.e-13,atol=0) for q in modes+fluxes):
        raise ValueError('Unexpected requested or recorded frequencies.')
    measured = {k:[] for k in ('flux','alpha','projection','electric','magnetic','time','steps','elapsed_step_s')}
    for fraction in (.8,.9,1.):
        target = fraction*180*scale
        begin = time.monotonic()
        sim.run(until=target-sim.meep_time())
        measured['elapsed_step_s'].append(time.monotonic()-begin)
        measured['time'].append(sim.meep_time()); measured['steps'].append(sim.fields.t)
        measured['flux'].append([mp.get_fluxes(q) for q in fluxes])
        native,proj,es,hs=[],[],[],[]
        for f,m,b in zip(fields,modes,profiles):
            a=sim.get_eigenmode_coefficients(m,[1],direction=mp.X,eig_parity=mp.ODD_Z,
                                              eig_resolution=mesh,eig_tolerance=1.e-11)
            native.append(a.alpha[0].copy())
            e=np.array([sim.get_dft_array(f,mp.Ez,i).ravel() for i in range(len(WAVES))])
            h=np.array([sim.get_dft_array(f,mp.Hy,i).ravel() for i in range(len(WAVES))])
            es.append(e);hs.append(h);proj.append(gauge_projection(e,h,b['e'],b['h'],b['weights']))
        measured['alpha'].append(native);measured['projection'].append(proj)
        measured['electric'].append(es);measured['magnetic'].append(hs)
    arrays = {k:np.array(v) for k,v in measured.items()}
    for k in ('e','h','weights','z','neff','edge','peak','vgrp','native_x_um'):
        arrays['basis_'+k]=np.array([b[k] for b in profiles])
    np.savez_compressed(file,wavelength_um=WAVES,**arrays)
    result = dict(schema=1,name=name,mesh=mesh,scale=scale,state=state,meep=mp.__version__,device='cpu',
                  sources=identities,raw_sha256=sha(file),raw_bytes=file.stat().st_size,
                  cells=[11*mesh,6*mesh],dt_um_over_c=sim.fields.dt,source_last_um_over_c=sim.fields.last_source_time(),
                  time_um_over_c=measured['time'],steps=measured['steps'],init_s=init,
                  advance_wall_s=sum(measured['elapsed_step_s']),total_wall_s=time.monotonic()-start,
                  outer_PML_um=.75,mode_aperture_z_um=[-1.25,1.25],port_x_um=[-1,6],
                  physical_flux_contour_um=[x0,x1,z0,z1],power_unit='per unit invariant transverse width',
                  native_mode_neff=arrays['basis_neff'].tolist(),field_gauge='Positive transverse Ez at fundamental mode maximum')
    record.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    sim.reset_meep()
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--mesh',type=int,required=True)
    p.add_argument('--scale',type=int,default=1);p.add_argument('--state',choices=['ridge','film','pattern'],required=True)
    args=p.parse_args(); print(json.dumps(stage(args.state,args.mesh,args.scale,args.data)),flush=True)

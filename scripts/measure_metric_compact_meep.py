"""Measure a finite eight-tooth grating independently with Meep, MPB and a real incident reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

WAVE = np.array([1.5, 1.525, 1.55, 1.575, 1.6])
C = .299792458
# Rectangles are taken from the original 40 nm registered metric archive in physical um.
X_SOURCE = (-1.2496493726797828, 4.836)
X_UPPER = (-1.4555729758939298, 5.160568122406877)
Y_UPPER = (-2.43, 2.43)
Y_PORT = (-1., 1.)
Z_PORT = (-.65, .91)
BOUND = np.array([[-4.597, -3.097, -3.597], [6.557, 3.097, 2.537]])
ORIGIN = BOUND.mean(axis=0)
PROTOCOL = Path('docs/verification/finite-fiber-compact-meep-protocol.json')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def mid(bounds):
    return sum(bounds)/2


def point(mp, x, y, z):
    return mp.Vector3(*(np.asarray([x,y,z])-ORIGIN))


def pieces(mp):
    silicon, oxide = mp.Medium(index=3.47), mp.Medium(index=1.44)
    def block(x0,x1,y0,y1,z0,z1,material):
        return mp.Block(center=point(mp,(x0+x1)/2,(y0+y1)/2,(z0+z1)/2),
                        size=mp.Vector3(x1-x0,y1-y0,z1-z0),material=material)
    geometry=[block(-8,9,-6,6,-6,-2,silicon),block(-8,9,-6,6,-2,.68,oxide),
              block(-8,-3,-.25,.25,0,.26,silicon), block(0,9,-1.5,1.5,0,.10,silicon)]
    corners=[(-3,-.25),(0,-1.5),(0,1.5),(-3,.25)]
    geometry.append(mp.Prism(vertices=[point(mp,x,y,0.) for x,y in corners],height=.26,material=silicon))
    for i in range(8):
        geometry.append(block(.62*i,.62*i+.496,-1.5,1.5,.10,.26,silicon))
    return geometry


def read_fields(sim, monitor, components):
    return np.array([[sim.get_dft_array(monitor,k,f) for k in components] for f in range(len(WAVE))])


def flux_below(eh,w):
    return .5*np.sum(w*np.real(eh[:,1]*eh[:,3].conj()-eh[:,0]*eh[:,4].conj()),axis=(-2,-1))


def return_mode(total,inc,weight):
    # Unconjugated reciprocity with the downward reference defines the upward receiver.
    e=total-inc
    v=-e[:,0]*inc[:,4]+e[:,1]*inc[:,3]+inc[:,0]*e[:,4]-inc[:,1]*e[:,3]
    return np.sum(weight*v,axis=(-2,-1))/(4*flux_below(inc,weight))


def dump_meta(arr,origin):
    x,y,z,w = arr
    return [np.asarray(v)+o for v,o in zip((x,y,z),origin)],np.asarray(w)


def solve(path,role,res):
    import meep as mp
    if len(os.sched_getaffinity(0))!=1 or os.environ.get('OMP_NUM_THREADS')!='1':
        raise RuntimeError('A single explicit CPU core is required.')
    path.mkdir(parents=True,exist_ok=True)
    stem=path/f'meep-compact-r{res}-{role}'
    meta=stem.with_suffix('.json')
    if meta.exists():
        old=json.loads(meta.read_bytes())
        if old['worker_sha256']!=sha(__file__) or old['raw_sha256']!=sha(stem.with_suffix('.npz')):
            raise ValueError('Existing acquisition or worker differs.')
        return old
    reference=None
    if role=='device':
        ref_path=path/f'meep-compact-r{res}-reference.json'
        ref=json.loads(ref_path.read_bytes())
        if ref['worker_sha256']!=sha(__file__) or ref['raw_sha256']!=sha(ref_path.with_suffix('.npz')):
            raise ValueError('A matching measured reference is required.')
        reference=np.load(ref_path.with_suffix('.npz'),allow_pickle=False)
    start=time.monotonic(); mp.verbosity(0)
    pulse=mp.GaussianSource(frequency=1/1.55,fwidth=.12,cutoff=3.)
    tilt=np.deg2rad(14.5)
    extent=BOUND[1]-BOUND[0]
    # Meep rounds the cell to integer field pixels; keep its origin and physical monitor requests fixed.
    source=mp.GaussianBeam3DSource(src=pulse,center=point(mp,mid(X_SOURCE),0,1.18),
            size=mp.Vector3(np.ptp(X_SOURCE),np.ptp(Y_UPPER),0),
            beam_x0=mp.Vector3(1.8-mid(X_SOURCE),0,0),beam_w0=1.5,
            beam_kdir=mp.Vector3(-np.sin(tilt),0,-np.cos(tilt)),beam_E0=mp.Vector3(0,1,0))
    sim=mp.Simulation(cell_size=mp.Vector3(*extent),resolution=res,sources=[source],
                      eps_averaging=True,boundary_layers=[mp.PML(.667)],geometry=pieces(mp) if role=='device' else [],
                      symmetries=[mp.Mirror(mp.Y,phase=-1)])
    freqs=(1/WAVE).tolist(); components=[mp.Ex,mp.Ey,mp.Ez,mp.Hx,mp.Hy,mp.Hz]
    upper=dict(center=point(mp,mid(X_UPPER),0,.930),size=mp.Vector3(np.ptp(X_UPPER),np.ptp(Y_UPPER),0))
    port=dict(center=point(mp,-3.465,0,mid(Z_PORT)),size=mp.Vector3(0,np.ptp(Y_PORT),np.ptp(Z_PORT)))
    flux=sim.add_flux(freqs,mp.FluxRegion(**upper,direction=mp.Z),decimation_factor=1)
    u=sim.add_dft_fields(components,freqs,**upper,yee_grid=False,decimation_factor=1)
    if reference is not None:
        mode=sim.add_mode_monitor(freqs,mp.ModeRegion(**port,direction=mp.X),decimation_factor=1)
        g=sim.add_dft_fields(components,freqs,**port,yee_grid=False,decimation_factor=1)
    sim.init_sim()
    axes,weights=dump_meta(sim.get_array_metadata(dft_cell=u),ORIGIN)
    if abs(weights.sum()-np.ptp(X_UPPER)*np.ptp(Y_UPPER))>1e-7:
        raise ValueError(f'Meep upper integration area {weights.sum()} differs from the matched aperture.')
    coords={k:a for k,a in zip(('upper_x','upper_y','upper_z'),axes)}
    coords['upper_weight']=weights
    if reference is not None:
        paxes,pweights=dump_meta(sim.get_array_metadata(dft_cell=g),ORIGIN)
        coords.update({k:a for k,a in zip(('port_x','port_y','port_z'),paxes)})
        coords['port_weight']=pweights
        for k in ('upper_x','upper_y','upper_z','upper_weight'):np.testing.assert_equal(coords[k],reference[k])
        if abs(pweights.sum()-np.ptp(Y_PORT)*np.ptp(Z_PORT))>1e-7:
            raise ValueError('Meep guide integration area differs from the matched aperture.')
    native_steps=[];wall=[];windows=[];native_flux=[];uf=[];gf=[];alpha=[];power=[];s11=[]
    source_last=sim.fields.last_source_time()/C
    init=time.monotonic()-start;settled=False
    for target_fs in (240,360,480,600,720):
        before=time.monotonic()
        sim.run(until=target_fs*C-sim.meep_time())
        wall.append(time.monotonic()-before);windows.append(sim.meep_time()/C);native_steps.append(int(sim.fields.t))
        if windows[-1]<=source_last:raise ValueError('The source still emits during this window.')
        native_flux.append(-np.asarray(mp.get_fluxes(flux)))
        uf.append(read_fields(sim,u,components))
        if role=='reference' and np.any(native_flux[-1]<=0):raise ValueError('The measured beam travels in the wrong direction.')
        if reference is not None:
            gf.append(read_fields(sim,g,components))
            coeff=sim.get_eigenmode_coefficients(mode,[1],direction=mp.X,eig_parity=mp.ODD_Y,eig_resolution=res,eig_tolerance=1e-9)
            alpha.append(coeff.alpha[0].copy())
            power.append(abs(alpha[-1][:,1])**2/reference['native_flux'][-1])
            s11.append(return_mode(uf[-1],reference['upper'][-1],weights))
        if len(uf)>=3:
            if reference is None:
                changes=np.abs(np.diff(native_flux[-3:],axis=0))/native_flux[-1]
                settled=bool(np.max(changes)<=.002)
            else:
                settled=bool(np.max(np.abs(np.diff(power[-3:],axis=0)))<=.003 and np.max(np.abs(np.diff(s11[-3:],axis=0)))<=.001)
        print(f'{role} r{res}: {windows[-1]:.3f} fs, {native_steps[-1]} steps, {wall[-1]:.2f} s CPU, settled={settled}',flush=True)
        if settled:break
    arrays=dict(wavelength_um=WAVE,native_flux=np.array(native_flux),upper=np.array(uf),time_fs=windows,
                native_steps=native_steps,cpu_wall_s=wall,**coords)
    if reference is not None:
        arrays.update(output=np.array(gf),alpha=np.array(alpha),power=np.array(power),s11=np.array(s11))
    archive=stem.with_suffix('.npz')
    np.savez_compressed(archive,**arrays)
    r=dict(scope='Independent compact finite Meep control, one native CPU core.',role=role,mesh_cells_um=res,
           meep=mp.__version__,threads=1,cpu_affinity=sorted(os.sched_getaffinity(0)),worker_sha256=sha(__file__),
           preregistration_sha256=sha(PROTOCOL),raw_sha256=sha(archive),raw_bytes=archive.stat().st_size,
           cpu_propagation_wall_s=wall,init_wall_s=init,total_wall_s=time.monotonic()-start,
           native_steps=native_steps,time_fs=windows,source_last_fs=source_last,duration_qualified=settled,
           symmetry='Ey-even electric mirror about y=0',grating_teeth=8,geometry_extents_um=BOUND.tolist(),
           source_beam_direction=[-float(np.sin(tilt)),0,-float(np.cos(tilt))],waist_location_um=[1.8,0,1.18],
           source_x_bounds_um=X_SOURCE,source_y_bounds_um=Y_UPPER,upper_x_bounds_um=X_UPPER,upper_y_bounds_um=Y_UPPER,
           requested_upper_z_um=.930,requested_guide_x_um=-3.465,guide_y_bounds_um=Y_PORT,guide_z_bounds_um=Z_PORT,
           native_grid_padding='Meep rounds the requested extent to integer pixels around its origin. DFT planes use native interpolation and their physical cubature is checked.',
           reference_sha256=ref['raw_sha256'] if reference is not None else None)
    meta.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    sim.reset_meep()
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resolution',type=int,choices=(18,24),required=True)
    p.add_argument('--role',choices=('reference','device'),required=True);a=p.parse_args()
    print(json.dumps(solve(a.output,a.role,a.resolution)),flush=True)

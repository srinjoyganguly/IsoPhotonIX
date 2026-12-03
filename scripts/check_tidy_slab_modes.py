"""Independent local Tidy3D mode calculation on the registered symmetric slab; no service calls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tidy3d as td
from tidy3d.plugins.mode import ModeSolver


def compare(store,mpb_dir,resolution):
    cutoff=1.44
    ybounds=np.linspace(-6,6,12*resolution+1)
    slab=td.Structure(geometry=td.Box(size=(td.inf,1.,td.inf)),medium=td.Medium(permittivity=4))
    sim=td.Simulation(size=(.2,12,0),run_time=1e-12,grid_spec=td.GridSpec(
        grid_x=td.UniformGrid(dl=1/resolution),grid_y=td.CustomGridBoundaries(coords=ybounds),
        grid_z=td.UniformGrid(dl=1/resolution)),medium=td.Medium(permittivity=cutoff**2),
        structures=[slab],boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    sampled_width={}
    for component in ('Ex','Ey','Ez'):
        cut=sim.epsilon(td.Box(size=(0,12,td.inf)),coord_key=component,freq=td.C_0/1.55)
        values=np.asarray(cut).reshape((-1,cut.sizes['y'],cut.sizes['z']))[0,:,0].real
        sampled_width[component]=float(np.sum((values-cutoff**2)/(4-cutoff**2))/resolution)
    mpb={p:np.load(mpb_dir/(p+'-96-12')/'arrays.npz') for p in ('TE','TM')}
    samples=mpb['TE']['wavelength_um'];rows=[];native={};start=time.perf_counter()
    for j,w in enumerate(samples):
        data=ModeSolver(simulation=sim,plane=td.Box(size=(0,12,td.inf)),mode_spec=td.ModeSpec(
           num_modes=12,target_neff=2.,precision='double',num_pml=(0,0),
           group_index_step=.001),freqs=[td.C_0/w]).data
        ne=data.n_complex.values.ravel();ng=data.n_group.values.ravel();ey_fraction=data.pol_fraction.te.values.ravel()
        for name,v in [('neff',ne),('group_index',ng),('ey_fraction',ey_fraction)]:native.setdefault(name,[]).append(v)
        for pol,key in [('TE','Ez'),('TM','Hz')]:
            # Tidy3D's 'te' fraction here reports Ey. Workbench TE uses Ez.
            ids=np.flatnonzero((ne.real>cutoff)&(ne.real<2)&(abs(ne.imag)<1e-5)&((ey_fraction<.001) if pol=='TE' else (ey_fraction>.999)))
            ids=ids[np.argsort(-ne.real[ids])]
            a=mpb[pol];field=getattr(data,key).squeeze(drop=True).transpose('y','mode_index')
            y=np.array(field.y);v=np.asarray(field);native.setdefault(key,[]).append(v)
            for order in np.flatnonzero(a['qualified'][j]):
                if int(order)>=len(ids):raise RuntimeError(f'Tidy3D missing an admitted modal order. mesh={resolution} wavelength={w} pol={pol} order={order} neff={ne} Ey_fraction={ey_fraction}')
                k=ids[order];y0=a['y_um'];f=v[:,k]
                fd=np.interp(y0,y,f.real)+1j*np.interp(y0,y,f.imag)
                fm=a['electric' if pol=='TE' else 'magnetic'][j,order,:,2]
                weight=np.where(abs(y0)<.5,1/4,1/cutoff**2) if pol=='TM' else np.ones(len(y0))
                overlap=float(abs(np.vdot(fm*weight,fd))**2/(np.vdot(fm*weight,fm).real*np.vdot(fd*weight,fd).real))
                rows.append(dict(polarization=pol,wavelength_um=float(w),order=int(order),tidy_neff=float(ne[k].real),tidy_ng=float(ng[k]),
                       neff_minus_mpb=float(ne[k].real-a['neff'][j,order]),ng_minus_mpb=float(ng[k]-a['group_index'][j,order]),
                       squared_scalar_overlap=overlap))
    file=store/('tidy-r'+str(resolution)+'.npz');np.savez_compressed(file,y_um=y,wavelength_um=samples,**native)
    for a in mpb.values():a.close()
    return dict(resolution=resolution,sampled_component_core_equivalent_width_um=sampled_width,native_and_compare_seconds=time.perf_counter()-start,rows=rows,archive_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                maximum_index_difference=max(abs(r['neff_minus_mpb']) for r in rows),maximum_group_difference=max(abs(r['ng_minus_mpb']) for r in rows),
                minimum_squared_overlap=min(r['squared_scalar_overlap'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('store',type=Path);p.add_argument('mpb_dir',type=Path);p.add_argument('receipt',type=Path)
    a=p.parse_args();a.store.mkdir(parents=True,exist_ok=True);td.config.logging.level='ERROR';td.config.simulation.use_local_subpixel=False
    runs=[compare(a.store,a.mpb_dir,res) for res in (64,128,192,384,768)]
    out=dict(schema='isophotonix-local-tidy3d-slab-mode-comparison-v1',engine='Installed Tidy3D '+td.__version__+' local CPU mode solver',
             source='https://docs.flexcompute.com/projects/tidy3d/en/latest/api/_autosummary/tidy3d.plugins.mode.ModeSolver.html',
             method='Independently solve 12 vector bands on a 12 µm transverse box, z invariant, standard closed transverse mode boundaries 6 µm from center, double precision, no subpixel package. Select guided orders by polarization then decreasing real propagation constant. Group index uses 0.001 frequency step. Compare all MPB r96 admitted branches. Native co-located Ez or Hz is interpolated onto MPB y nodes only for normalized squared profile overlap; no fitted indices or geometry.',
             additional_meshes='After observing r64/128/192 max index differences of 0.01016/0.00504/0.00337 against fixed r96 MPB, added r384/768 and inspected actual Tidy3D Yee-sampled core equivalent widths to distinguish a finite-interface effect.',pilot='Six- and twelve-band pilot searches with 0.25 µm y absorbers encountered spurious complex PML eigenvalues crowding the search interval, and missed registered guided orders. The reported lossless cross section uses the documented default closed mode boundaries; TE/TM fields decay within the registered window.',scope='Supplemental cross-engine check, using local Tidy3D software rather than published web-service output. The native arrays retain all twelve eigenvalues and fields including excluded branches.',runs=runs)
    a.receipt.write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10));print([(r['resolution'],r['maximum_index_difference'],r['maximum_group_difference'],r['minimum_squared_overlap']) for r in runs])

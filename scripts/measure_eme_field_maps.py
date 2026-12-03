"""Independent Meep DFT field maps against actual mode-matched fields in physical coordinates."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def fdtd(mesh,side,folder):
    import meep as mp
    from measure_planar_eme_meep import HEIGHT,profile,geometry
    parts=geometry('step',1);srcw,n=parts[0 if side==0 else -1][2:];lam=1.55
    @lru_cache(maxsize=2048)
    def amp(y):return float(profile(np.asarray(y),lam,srcw,n)[0])
    src=mp.Source(mp.GaussianSource(frequency=1/lam,fwidth=.16/lam,cutoff=4),component=mp.Ez,center=mp.Vector3((-2.5,2.5)[side]),
                  size=mp.Vector3(0,HEIGHT),amp_func=lambda p:amp(p.y))
    geom=[mp.Block(center=mp.Vector3((a+b)/2),size=mp.Vector3(b-a,w,mp.inf),material=mp.Medium(index=n)) for a,b,w,n in parts]
    mp.verbosity(0)
    sim=mp.Simulation(cell_size=mp.Vector3(8,HEIGHT),resolution=mesh,boundary_layers=[mp.PML(.75,direction=mp.X)],geometry=geom,sources=[src],eps_averaging=True)
    comps=[mp.Ez,mp.Hx,mp.Hy]
    probe=sim.add_dft_fields(comps,1/lam,0,1,center=mp.Vector3(),size=mp.Vector3(2,HEIGHT),yee_grid=False)
    maps=[];times=[];t=time.perf_counter()
    for first in (True,False):
        if first:sim.run(until_after_sources=100)
        else:sim.run(until=50)
        times.append(sim.meep_time())
        maps.append([np.asarray(sim.get_dft_array(probe,c,0)).T for c in comps])
    x,y,_,weights=sim.get_array_metadata(dft_cell=probe)
    file=folder/f'field-r{mesh}-p{side}.npz'
    np.savez_compressed(file,field_values=maps,x_um=x,y_um=y,native_area_weights=np.asarray(weights).T,
                        time_um_c=times,wavelength_um=lam,resolution=mesh,launch=side)
    sim.reset_meep()
    metadata={'meep':mp.__version__,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'elapsed_s':time.perf_counter()-t,'native_times_um_c':times}
    file.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+chr(10));return metadata


def project_reference(directory,mesh,side):
    from measure_planar_eme_meep import amplitudes
    table=json.loads((directory/f'step-1-r{mesh}.json').read_bytes())
    record=table['native_stages'][side]['reference'];wanted=record['npz_sha256']
    p=next(path.with_suffix('.npz') for path in directory.glob('*.json') if json.loads(path.read_bytes()).get('npz_sha256')==wanted)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==wanted
    cfg=record['configuration'];_,_,width,n=cfg['sections'][0]
    assert cfg['planes_x']==[-1.,1.] and cfg['source_x']==(-2.5,2.5)[side] and len(cfg['sections'])==1
    return amplitudes(p,[(width,n)]*2)[-1,side,1,side],wanted


def interp(values,old_x,old_y,x,y):
    # Separable linear interpolation is valid for complex values and preserves physical axes.
    along_x=np.stack([np.interp(x,old_x,row) for row in values])
    return np.column_stack([np.interp(y,old_y,along_x[:,i]) for i in range(len(x))])


def compare(folder,ref_folder):
    from backend.eme_engine import solve_wavelength
    rows=[]
    for mesh in (24,48):
        reference=json.loads((ref_folder/f'step-1-r{mesh}.json').read_bytes())
        sections=[dict(left_um=max(-1,a),right_um=min(1,b),center_y_um=0,width_um=w,index=n) for a,b,w,n in reference['sections']]
        spec=dict(sections=sections,span_y_um=4.,transverse_cells=4*mesh,mode_count=48,cladding_index=1.,field_x_samples=193)
        model=solve_wavelength(spec,1.55,True)['field']
        for side in (0,1):
            file=folder/f'field-r{mesh}-p{side}.npz';meta=json.loads(file.with_suffix('.json').read_bytes())
            assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['sha256']
            with np.load(file) as raw:
                rawx=raw['x_um'];eligible=(rawx>=-1)&(rawx<=1);x=rawx[eligible];y=raw['y_um']
                fields=raw['field_values'][:,:,:,eligible]
            inc,sha=project_reference(ref_folder,mesh,side)
            target=fields[-1]/inc
            # Per-component convergence is independent of the arbitrary (common) native DFT amplitude.
            drift=np.linalg.norm((fields[1]-fields[0]).reshape(3,-1),axis=1)/np.linalg.norm(fields[1].reshape(3,-1),axis=1)
            result={'mesh':mesh,'input_port':side,'native_field_sha256':meta['sha256'],'native_reference_sha256':sha,'native_elapsed_s':meta['elapsed_s'],
                    'incident_amplitude':[float(inc.real),float(inc.imag)],'late_window_relative_l2':drift.tolist(),'native_window_pass':bool(np.all(drift<=.002)),
                    'coordinate_extents_um':[float(min(x)),float(max(x)),float(min(y)),float(max(y))],'coordinate_counts':[len(x),len(y)],'components':{}}
            matched=np.stack([interp(model[k][side],model['x_um'],model['y_um'],x,y) for k in ('electric_z','magnetic_x','magnetic_y')])
            for m,component in enumerate(('Ez','Hx','Hy')):
                values={}
                for k,xx in [('full',np.ones(len(x),bool)),('junction',abs(x)<=.25)]:
                    a,b=matched[m][:,xx],target[m][:,xx]
                    relative=float(np.linalg.norm(a-b)/np.linalg.norm(b));angle=float(np.angle(np.vdot(b,a)))
                    values[k]={'relative_complex_l2':relative,'phase_of_inner_product_rad':angle,'pass':relative<=.08 and abs(angle)<=.08}
                result['components'][component]=values
            # Excluded half-cells end on physical PEC walls (tangential Ez vanishes); integrate trapezoidally to the walls.
            def flux(f):
                local=-.5*np.real(f[0]*f[2].conj())
                return np.trapezoid(np.pad(local,((1,1),(0,0))),np.r_[-2,y,2],axis=0)
            p,q=flux(matched),flux(target)
            error=float(np.max(abs(p-q))/np.max(abs(q)))
            result['signed_axial_power']={'meep_range':[float(q.min()),float(q.max())],'eme_range':[float(p.min()),float(p.max())],
                                          'max_error_over_peak':error,'pass':error<=.04}
            rows.append(result)
    return {'schema':'isophotonix-planar-eme-independent-field-map-v1','normalization':'Independently projected native directional unit-power reference, no fit or phase offset.',
            'procedure':'scripts/measure_eme_field_maps.py','rows':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--acquire',action='store_true')
    p.add_argument('--references',type=Path);p.add_argument('--receipt',type=Path);o=p.parse_args();o.folder.mkdir(exist_ok=True,parents=True)
    if o.acquire:
        for mesh in (24,48):
            for port in (0,1):print(mesh,port,fdtd(mesh,port,o.folder),flush=True)
    if o.receipt:
        report=compare(o.folder,o.references);o.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10))

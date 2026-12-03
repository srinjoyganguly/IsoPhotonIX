"""Independent native FDTD verification of the bilateral finite-wall TE mode-matching study."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import meep as mp
import numpy as np
from scipy.optimize import brentq

HEIGHT=4.
WAVES=np.array([1.5,1.55,1.6])


def profile(y,wavelength,width,index):
    """Fundamental even Ez in a centered dielectric strip between physical PEC walls."""
    k0=2*np.pi/wavelength
    if width==HEIGHT:
        return np.cos(np.pi*y/HEIGHT),np.sqrt((k0*index)**2-(np.pi/HEIGHT)**2)
    contrast=k0*np.sqrt(index**2-1)
    def residual(h):
        alpha=np.sqrt(max(0,contrast**2-h**2))
        tail=alpha/math.tanh(alpha*(HEIGHT-width)/2) if alpha>1e-10 else 2/(HEIGHT-width)
        return h*math.tan(h*width/2)-tail
    high=min(contrast,(np.pi/width)*(1-1e-10))
    h=brentq(residual,0.,high)
    alpha=np.sqrt(contrast**2-h**2)
    core=np.cos(h*y)
    tail=np.cos(h*width/2)*np.sinh(alpha*(HEIGHT/2-np.abs(y)))/np.sinh(alpha*(HEIGHT-width)/2)
    return np.where(abs(y)<=width/2,core,tail),np.sqrt((k0*index)**2-h**2)


def geometry(case,count):
    if case=='fresnel':return [(-4,0,4.,1.5),(0,4,4.,2.)]
    if case=='step':return [(-4,0,1.,2.4),(0,4,.5,2.4)]
    edges=np.linspace(-.5,.5,count+1)
    return [(-4,-.5,1.,2.4),*[(a,b,1.-.5*((a+b)/2+.5),2.4) for a,b in zip(edges[:-1],edges[1:])],(.5,4,.5,2.4)]


def native(mesh,sections,side,folder):
    # Source and port names are purely physical. Left and right straight references can be reused exactly.
    config={'resolution':mesh,'sections':sections,'side':side,'wavelengths':WAVES.tolist(),'source_x':(-2.5,2.5)[side],
            'planes_x':[-1.,1.],'pec_y':[-2.,2.],'pml_x':.75,'after_source':100,'supplemental':50,'Meep':mp.__version__,
            'implementation':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]
    path=folder/(key+'.npz');record=path.with_suffix('.json')
    if record.exists():
        receipt=json.loads(record.read_bytes())
        if receipt['npz_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise IOError('Saved input field archive was modified.')
        return path,receipt
    started=time.perf_counter()
    w_src,n_src=sections[0 if side==0 else -1][2:]
    def transverse(p):
        return float(profile(np.asarray(p.y),1.55,w_src,n_src)[0])
    # Cache analytic source samples. Meep calls the amplitude function on Yee-grid coordinates.
    from functools import lru_cache
    @lru_cache(maxsize=2048)
    def amplitude(y):
        return transverse(mp.Vector3(0,y))
    src=mp.Source(mp.GaussianSource(frequency=1/1.55,fwidth=.16/1.55,cutoff=4),component=mp.Ez,
                  center=mp.Vector3(config['source_x']),size=mp.Vector3(0,HEIGHT),amp_func=lambda p:amplitude(p.y))
    objects=[mp.Block(center=mp.Vector3((a+b)/2),size=mp.Vector3(b-a,width,mp.inf),material=mp.Medium(index=n))
             for a,b,width,n in sections]
    sim=mp.Simulation(cell_size=mp.Vector3(8,HEIGHT),resolution=mesh,boundary_layers=[mp.PML(.75,direction=mp.X)],
                      geometry=objects,sources=[src],eps_averaging=True)
    probes=[sim.add_dft_fields([mp.Ez,mp.Hy],1/WAVES,center=mp.Vector3(x),size=mp.Vector3(0,HEIGHT),yee_grid=False)
            for x in config['planes_x']]
    snapshots=[];times=[]
    for late in (False,True):
        if late:sim.run(until=50)
        else:sim.run(until_after_sources=100)
        fields=[[[np.asarray(sim.get_dft_array(p,c,k)).squeeze() for c in (mp.Ez,mp.Hy)] for k in range(len(WAVES))] for p in probes]
        snapshots.append(fields);times.append(sim.meep_time())
    coords=[sim.get_array_metadata(dft_cell=p) for p in probes]
    y=np.asarray(coords[0][1]);weights=np.asarray(coords[0][3]).squeeze()
    assert np.array_equal(y,coords[1][1]) and len(y)==len(weights) and len(y)==len(snapshots[0][0][0][0])
    sim.reset_meep()
    np.savez_compressed(path,wavelength_um=WAVES,port_fields=np.asarray(snapshots),y_um=y,quadrature_um=weights,
                        time_um_c=times,planes_x_um=config['planes_x'])
    result={'configuration':config,'npz_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'elapsed_s':time.perf_counter()-started}
    record.write_text(json.dumps(result,indent=2)+chr(10));return path,result


def amplitudes(path,ends):
    with np.load(path) as a:
        raw=a['port_fields'];y=a['y_um'];weights=a['quadrature_um']
        result=np.empty((*raw.shape[:3],2),complex)
        for side,(width,n) in enumerate(ends):
            for j,w in enumerate(WAVES):
                phi,beta=profile(y,w,width,n)
                phi/=np.sqrt(np.sum(weights*phi**2));ratio=beta*w/(2*np.pi)
                E=np.sum(raw[:,side,j,0]*phi*weights,axis=-1)
                H=np.sum(raw[:,side,j,1]*phi*weights,axis=-1)
                result[:,side,j,0]=np.sqrt(ratio/2)*(E-H/ratio)/2
                result[:,side,j,1]=np.sqrt(ratio/2)*(E+H/ratio)/2
    return result


def measure(mesh,case,count,folder):
    segments=geometry(case,count)
    matrix=np.zeros((2,len(WAVES),2,2),complex);incident=[];records=[]
    ends=[s[2:] for s in (segments[0],segments[-1])]
    for port,(w,n) in enumerate(ends):
        ref,ref_receipt=native(mesh,[(-4,4,w,n)],port,folder)
        dev,dev_receipt=native(mesh,segments,port,folder)
        a=amplitudes(ref,[(w,n),(w,n)]);b=amplitudes(dev,ends)
        inc=a[:,port,:,port]
        incident.append(np.abs(inc[-1])**2)
        matrix[:,:,port,port]=(b[:,port,:,1-port]-a[:,port,:,1-port])/inc
        matrix[:,:,1-port,port]=b[:,1-port,:,port]/inc
        records.append({'side':port,'reference':ref_receipt,'device':dev_receipt})
    delta=np.max(abs(matrix[1]-matrix[0]),axis=(1,2))
    fraction=np.min(np.array(incident)/np.max(incident,axis=1)[:,None],axis=0)
    out={'geometry':case,'segments':count,'resolution':mesh,'wavelength_um':WAVES.tolist(),'sections':segments,
         's_real':matrix[-1].real.tolist(),'s_imag':matrix[-1].imag.tolist(),'late_change':delta.tolist(),'incident_fraction':fraction.tolist(),
         'valid':((delta<=.002)&(fraction>=1e-4)).tolist(),'native_stages':records,'native_source':'scripts/measure_planar_eme_meep.py'}
    (folder/(case+'-'+str(count)+'-r'+str(mesh)+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10))
    print(case,count,mesh,'S:',matrix[-1,:,0,0],matrix[-1,:,1,0],'temporal drift:',delta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('--cases',nargs='+',choices=['fresnel','step','taper4','taper8'],default=['fresnel','step','taper4','taper8'])
    p.add_argument('--resolutions',nargs='+',type=int,default=[24,48])
    args=p.parse_args();mp.verbosity(0);args.folder.mkdir(parents=True,exist_ok=True)
    for mesh in args.resolutions:
        for case in args.cases:measure(mesh,'taper' if case.startswith('taper') else case,int(case[-1]) if case.startswith('taper') else 1,args.folder)

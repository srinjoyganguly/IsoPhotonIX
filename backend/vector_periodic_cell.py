"""Finite-time vector Maxwell response of a subwavelength doubly periodic cell at normal incidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def example():
    return dict(schema='isophotonix-vector-periodic-cell-v1',device='cpu',period_um=1.0,wavelength_um=1.55,
                width_um=.68,length_um=.26,height_um=.24,index=2.,rotation_deg=30.,resolution=25,
                structure='post')


def validated(spec):
    if not isinstance(spec,dict) or set(spec)!=set(example()):
        raise ValueError('Supply one versioned 2D-periodic cell specification with all physical dimensions.')
    if spec['schema']!=example()['schema'] or spec['device']!='cpu' or spec['structure'] not in ('post','film','empty'):
        raise ValueError('Select the Meep CPU route and a post, film or empty cell.')
    bounds = {'period_um':(.2,4.),'wavelength_um':(.21,6.),'height_um':(.02,2.),
              'width_um':(.02,4.),'length_um':(.02,4.),'index':(1.,5.),'rotation_deg':(-180.,180.)}
    for key,(low,high) in bounds.items():
        if type(spec[key]) not in (int,float) or not low<=spec[key]<=high:
            raise ValueError(f'{key} must be a finite number between {low} and {high}.')
    r,p,w=spec['resolution'],spec['period_um'],spec['wavelength_um']
    if type(r) is not int or not 12<=r<=96 or abs(p*r-round(p*r))>1e-8:
        raise ValueError('Choose 12–96 cells/µm with an integer number of cells per period.')
    a=math.radians(spec['rotation_deg'])
    if spec['structure']=='post' and any(u*abs(math.cos(a))+v*abs(math.sin(a))>p+1e-10
               for u,v in [(spec['width_um'],spec['length_um']),(spec['length_um'],spec['width_um'])]):
        raise ValueError('The rotated post must fit inside its unit cell.')
    if w<=p or round(p*r)**2*math.ceil((spec['height_um']+2.5*w)*r)>2_500_000:
        raise ValueError('Use a subwavelength air period and at most 2.5 million spatial cells.')
    return spec


def physical_spec(geometry,post_id,wavelength,resolution):
    if len(geometry['objects'])!=1 or geometry['objects'][0]['id']!=post_id:
        raise ValueError('This cell supports one explicitly selected finite rectangular post.')
    post=geometry['objects'][0];dom=geometry['domain']
    if post['kind']!='box' or any(abs(v)>1e-10 for v in post['position'].values()) or abs(dom['x']-dom['y'])>1e-8:
        raise ValueError('Use a centred rectangular post in a square lateral period.')
    if post.get('material_id'):
        mat=next((m for m in geometry.get('materials',[]) if m['id']==post['material_id']),None)
        if mat is None or mat['model']!='constant-nk' or mat['k']!=0 or abs(mat['n']-post['refractive_index'])>1e-8:
            raise ValueError('Select a declared lossless constant-index material.')
    return validated(dict(example(),period_um=dom['x'],width_um=post['size']['x'],length_um=post['size']['y'],
                       height_um=post['size']['z'],index=post['refractive_index'],rotation_deg=post['rotation_deg'],
                       resolution=resolution,wavelength_um=wavelength))


def _fields(spec,structure,polarization,captured=None):
    import meep as mp
    import numpy as np
    mp.verbosity(0)
    p,h,w,r=spec['period_um'],spec['height_um'],spec['wavelength_um'],spec['resolution']
    angle=math.radians(spec['rotation_deg'])
    half=h/2; source_z=-half-.49*w
    plane=half+.32*w
    pol=(mp.Ex,mp.Ey)[polarization]
    geometry=[]
    if structure!='empty':
        size=mp.Vector3(mp.inf,mp.inf,h) if structure=='film' else mp.Vector3(spec['width_um'],spec['length_um'],h)
        geometry=[mp.Block(size=size,center=mp.Vector3(),material=mp.Medium(index=spec['index']),
                           e1=mp.Vector3(math.cos(angle),math.sin(angle)),e2=mp.Vector3(-math.sin(angle),math.cos(angle)))]
    options={'backend':'cpu'} if hasattr(mp.fields,'backend_name') else {}
    sim=mp.Simulation(**options,cell_size=mp.Vector3(p,p,h+2.5*w),resolution=r,k_point=mp.Vector3(),
                      boundary_layers=[mp.PML(.55*w,direction=mp.Z)],geometry=geometry,
                      sources=[mp.Source(mp.GaussianSource(1/w,fwidth=.35/w,cutoff=5),component=pol,
                                         center=mp.Vector3(z=source_z),size=mp.Vector3(p,p))])
    monitors=[sim.add_dft_fields([mp.Ex,mp.Ey],1/w,0,1,center=mp.Vector3(z=z),size=mp.Vector3(p,p))
              for z in (-plane,plane)]
    def sample(dft):
        weights=sim.get_array_metadata(dft_cell=dft)[3]
        return [np.sum(sim.get_dft_array(dft,c,0)*weights)/np.sum(weights) for c in (mp.Ex,mp.Ey)]
    if options:
        sim.init_sim()
        if sim.fields.backend_name()!='cpu':
            raise RuntimeError('Vector periodic cells require Meep CPU.')
    sim.run(until_after_sources=35*w)
    prior=np.array([sample(m) for m in monitors])
    sim.run(until=12*w)
    final=np.array([sample(m) for m in monitors])
    if captured is not None:
        monitor=monitors[1]
        x,y,_,weights=sim.get_array_metadata(dft_cell=monitor)
        captured.update(x_um=np.asarray(x),y_um=np.asarray(y),weights=np.asarray(weights),
                        sampled_e=np.stack([sim.get_dft_array(monitor,c,0) for c in (mp.Ex,mp.Ey)]))
    steps=int(sim.fields.t)
    sim.reset_meep()
    return final,prior,steps


def measure(spec,field_planes=None):
    import meep as mp
    import numpy as np
    validated(spec)
    started=time.monotonic()
    rmat=np.zeros((2,2),complex); tmat=rmat.copy()
    stages=[]
    for j in range(2):
        start=time.monotonic()
        ref,old_ref,nref=_fields(spec,'empty',j)
        captured={} if field_planes is not None else None
        obs,old_obs,ndev=_fields(spec,spec['structure'],j,captured)
        scale=abs(ref[:,j]).min()
        if scale<1e-15:
            raise ValueError('Insufficient reference excitation.')
        late=float(max(np.max(abs(ref-old_ref)),np.max(abs(obs-old_obs)))/scale)
        # Move the backward wave to the incident film face; transmission is relative to an empty cell.
        rmat[:,j]=(obs[0]-ref[0])/ref[0,j]*np.exp(-4j*np.pi*.32)
        tmat[:,j]=obs[1]/ref[1,j]
        if captured is not None:
            field_planes.update({k:captured[k] for k in ('x_um','y_um','weights')})
            field_planes['transmitted_e_'+'xy'[j]]=captured['sampled_e']/ref[1,j]
        stages.append(dict(polarization='xy'[j],reference_steps=nref,device_steps=ndev,
                           late_field_change_over_incident=late,cpu_worker_elapsed_s=time.monotonic()-start))
    def pack(matrix):
        return np.stack((matrix.real,matrix.imag),axis=-1).tolist()
    return dict(schema='isophotonix-vector-periodic-result-v1',config=spec,solver='Meep',version=mp.__version__,
                actual_device='CPU',matrix_order='outgoing x,y; incident x,y; [real,imag]',
                t=pack(tmat),r=pack(rmat),zero_order_power_sum=(abs(rmat)**2+abs(tmat)**2).sum(axis=0).tolist(),
                stages=stages,settled=all(s['late_field_change_over_incident']<.001 for s in stages),
                reference='Empty-cell forward transmission and reflection at incident film face in air.',
                implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_s=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    value=measure(json.loads(args.input.read_bytes()))
    with args.output.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')

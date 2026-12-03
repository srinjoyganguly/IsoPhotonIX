"""Bounded longitudinal passive DBR cavity and its independent outgoing-wave poles."""
import math
import numpy as np


def design(left_pairs,right_pairs,resolution,sigma_d):
    for x in (left_pairs,right_pairs,resolution):
        if type(x) is not int:raise ValueError('Mirror pair counts and resolution must be integers.')
    if not (2<=left_pairs<=3 and 2<=right_pairs<=3 and resolution in (64,128,256)):
        raise ValueError('Choose 2–3 quarter-wave pairs per mirror and 64, 128 or 256 cells/µm.')
    if type(sigma_d) not in (int,float) or not math.isfinite(sigma_d) or not 0<=sigma_d<=.10:
        raise ValueError('Central passive conductivity must be between 0 and 0.10 c/µm.')
    layers=[{'center_um':0.,'thickness_um':.25,'index':3.,'sigma_d':sigma_d,'role':'cavity'}]
    for sign,count in ((-1,left_pairs),(1,right_pairs)):
        edge=.125
        for pair in range(count):
            for name,n,w in [('L',1.5,.25),('H',3.,.125)]:
                layers.append(dict(center_um=sign*(edge+w/2),thickness_um=w,index=n,sigma_d=0.,
                                   role=('left' if sign<0 else 'right')+'-'+str(pair+1)+name))
                edge+=w
    return {'schema':'isophotonix-passive-dbr-v1','left_pairs':left_pairs,'right_pairs':right_pairs,
        'sigma_d':sigma_d,'resolution':resolution,'layers':sorted(layers,key=lambda v:v['center_um']),
        'cladding_index':1.5,'cell_z_um':6.,'pml_um':.75,'planes_z_um':[-1.625,1.625],
        'design_wavelength_um':1.5,'source_z_um':.03125,'probe_z_um':-.03125,'after_source_um_c':110.}


def compile_scene(config):
    scene=config['geometry'];items=scene['objects'];domain=scene['domain']
    materials={m['id']:m for m in scene.get('materials',[])}
    def near(a,b):return abs(a-b)<=1e-9
    if (scene['mode']!='draft-3d' or not near(domain['z'],6.) or scene.get('components') or scene.get('connections')):
        raise ValueError('The isolated DBR requires a 6 µm longitudinal cell and full transverse planar layers.')
    core=[o for o in items if o['id']==config['core_object_id']]
    if len(core)!=1 or not near(core[0]['position']['z'],0.):
        raise ValueError('The selected cavity core must be centered at z=0.')
    layers=sorted(items,key=lambda o:o['position']['z'])
    left=sum(o['position']['z']< -1e-9 for o in items)
    right=sum(o['position']['z']>1e-9 for o in items)
    if left%2 or right%2 or left+right+1!=len(items):
        raise ValueError('Each mirror requires complete low/high layer pairs.')
    cfg=design(left//2,right//2,config['resolution'],config['sigma_d_per_um'])
    for o,l in zip(layers,cfg['layers']):
        material=materials.get(o.get('material_id'))
        if material and (material['model']!='constant-nk' or material['k']!=0.):
            raise ValueError('DBR layers require the registered real index; loss is the declared core conductivity.')
        if (o['kind']!='box' or o['rotation_deg']!=0. or any(not near(o['position'][a],0.) or
            not near(o['size'][a],domain[a]) for a in 'xy') or not near(o['refractive_index'],l['index'])
                or not near(o['size']['z'],l['thickness_um']) or not near(o['position']['z'],l['center_um'])):
            raise ValueError('Every DBR layer must match the full-transverse 1.5 µm quarter-wave design and its physical position.')
    return cfg


def pole_denominator(f,cfg):
    """Tangential E,H continuity with exp(-iωt) and two outgoing half spaces."""
    M=np.eye(2,dtype=complex);n0=cfg['cladding_index']
    for item in cfg['layers']:
        n=item['index']*np.sqrt(1.+1j*item['sigma_d']/(2*np.pi*f))
        theta=2*np.pi*f*n*item['thickness_um']
        c,s=np.cos(theta),-1j*np.sin(theta)
        M=M@np.array([[c,s/n],[s*n,c]])
    return n0*M[0,0]+n0*n0*M[0,1]+M[1,0]+n0*M[1,1]


def outgoing_pole(cfg):
    f=complex(1/cfg['design_wavelength_um'],-.003)
    for _ in range(40):
        v=pole_denominator(f,cfg)
        if abs(v)<1e-10:break
        h=1e-7
        d=(pole_denominator(f+h,cfg)-pole_denominator(f-h,cfg))/(2*h)
        if abs(d)<1e-14:raise ValueError('Complex pole derivative vanished.')
        f-=v/d
    if f.real<=0 or f.imag>=0 or abs(pole_denominator(f,cfg))>1e-8:
        raise ValueError('Outgoing passive complex pole did not converge.')
    return {'frequency_per_um':f.real,'imag_frequency_per_um':f.imag,'q':-f.real/(2*f.imag),
            'kappa_energy_per_um_c':-4*np.pi*f.imag,'pole_residual':abs(pole_denominator(f,cfg))}


def acquire(config):
    """Return native cumulative source-free time/energy/flux traces with physical planes."""
    import meep as mp
    import time
    import platform
    started=time.perf_counter();r=config['resolution'];length=config['cell_z_um']
    geometry=[mp.Block(center=mp.Vector3(z=o['center_um']),size=mp.Vector3(mp.inf,mp.inf,o['thickness_um']),
               material=mp.Medium(index=o['index'],D_conductivity=o['sigma_d'])) for o in config['layers']]
    mp.verbosity(0)
    sim=mp.Simulation(dimensions=1,resolution=r,cell_size=mp.Vector3(z=length),geometry=geometry,
        default_material=mp.Medium(index=config['cladding_index']),boundary_layers=[mp.PML(config['pml_um'])],
        sources=[mp.Source(mp.GaussianSource(1/config['design_wavelength_um'],fwidth=.13,cutoff=4.),
                          component=mp.Ex,center=mp.Vector3(z=config['source_z_um']))])
    left,right=config['planes_z_um'];vol=mp.Volume(center=mp.Vector3(z=(left+right)/2),size=mp.Vector3(z=right-left))
    core=mp.Volume(center=mp.Vector3(),size=mp.Vector3(z=.25))
    probes=[mp.Volume(center=mp.Vector3(z=z),size=mp.Vector3()) for z in (left,right)]
    trace=[]
    try:
        sim.run(until_after_sources=0)
        start=float(sim.meep_time())
        def sample(sim):
            t=float(sim.meep_time())
            if trace and t==trace[-1][0]:return
            e=complex(sim.get_field_point(mp.Ex,mp.Vector3(z=config['probe_z_um'])))
            if abs(e.imag)>1e-12:raise ValueError('Expected a real-time probe field.')
            trace.append([t,e.real,sim.field_energy_in_box(vol),-sim.flux_in_box(mp.Z,probes[0]),
                sim.flux_in_box(mp.Z,probes[1]),2*config['sigma_d']*sim.electric_energy_in_box(core)])
        sim.run(mp.at_every(.125,mp.synchronized_magnetic(sample)),until=config['after_source_um_c'])
        t,e,u,fl,fr,pa=np.asarray(trace,dtype=float).T
        if not all(np.isfinite(x).all() for x in (t,e,u,fl,fr,pa)) or np.any(u<0) or max(abs(e))==0:
            raise ValueError('Cavity has nonfinite energy, flux or no measured free field.')
        data=dict(time_um_c=t,time_after_source_um_c=t-start,probe_ex=e,energy=u,escape_front=fl,
                  escape_rear=fr,absorbed_core=pa)
        span=mp.Vector3(z=length)
        data.update(field=np.asarray(sim.get_array(component=mp.Ex,center=mp.Vector3(),size=span)),
                    epsilon=np.asarray(sim.get_array(component=mp.Dielectric,center=mp.Vector3(),size=span)),
                    z_um=np.asarray(sim.get_array_metadata(center=mp.Vector3(),size=span)[2]))
        meta=dict(actual_device='CPU',solver='Meep',version=mp.__version__,numpy=np.__version__,python=platform.python_version(),
            source_end_um_c=start,grid_cells=round(length*r),time_steps=int(sim.timestep()),wall_seconds=time.perf_counter()-started,
            energy_units='Arbitrary consistent Meep E,H units per transverse area',power_units='outward power per transverse area',
            ports_z_um=[left,right],field_component='Ex',magnetic_sampling='synchronized to electric field')
        return data,meta
    finally:sim.reset_meep()

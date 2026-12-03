"""Native MPB E/H modal spectra with an open-slab cutoff and finite-supercell admission."""
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .slab_mode_theory import TAIL_LIMIT,analytic_group,dispersion,physical,profile


def acquire(config,output):
    import meep as mp
    from meep import mpb
    mp.verbosity(0);mpb.verbosity(0)
    cfg=SimpleNamespace(**config);model=physical(config['geometry'],cfg)
    n,nc,d,L=[model[k] for k in ('core_index','cladding_index','thickness_um','span_um')]
    pol=cfg.polarization;waves=np.array(cfg.wavelength_um);ny=model['grid_cells'];m=cfg.mode_count
    shape=(len(waves),m)
    a={k:np.full(shape,np.nan) for k in ('neff','analytic_neff','group_index','analytic_group_index','profile_overlap','tail','power')}
    # Native MPB array sampling uses y_j = j*L/N-L/2.
    y=np.arange(ny)*L/ny-L/2
    a.update(wavelength_um=waves,y_um=y,order=np.arange(m),computed=np.zeros(shape,bool),qualified=np.zeros(shape,bool),
        electric=np.full((*shape,ny,3),np.nan+1j*np.nan),magnetic=np.full((*shape,ny,3),np.nan+1j*np.nan),
        analytic_profile=np.full((*shape,ny),np.nan),profile_gram=np.full((*shape,m),np.nan+1j*np.nan))
    reasons=[];timing=[];started=time.perf_counter()
    weight=np.where(abs(y)<d/2,1/n**2,1/nc**2) if pol=='TM' else np.ones(ny)
    dy=L/ny
    for j,wave in enumerate(waves):
        tic=time.perf_counter();codes=[];admitted=[]
        for order in range(m):
            root=dispersion(wave,order,n,nc,d,pol)
            if root is None:
                codes.append('cutoff');continue
            ne,h,alpha=root;a['analytic_neff'][j,order]=ne
            ng=analytic_group(wave,order,n,nc,d,pol);a['analytic_group_index'][j,order]=ng if ng is not None else np.nan
            tail=math.exp(-alpha*(L-d)/2);a['tail'][j,order]=tail
            mode=profile(y,order,d,h,alpha);mode/=math.sqrt(np.sum(mode**2*weight)*dy)
            a['analytic_profile'][j,order]=mode
            if tail>TAIL_LIMIT:
                codes.append('insufficient cladding');continue
            admitted.append(order);codes.append('pending')
        scalars={}
        for order in admitted:
            freq=1/float(wave)
            ms=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,L,0)),
                geometry=[mp.Block(center=mp.Vector3(),size=mp.Vector3(mp.inf,d,mp.inf),material=mp.Medium(index=n))],
                default_material=mp.Medium(index=nc),resolution=cfg.resolution,num_bands=order+1,
                deterministic=True,tolerance=1e-11,mesh_size=3,optimize_grid_size=False)
            measured={}
            def capture(solver,band):
                e=np.asarray(solver.get_efield(band,bloch_phase=False)).reshape((-1,3)).copy()
                h=np.asarray(solver.get_hfield(band,bloch_phase=False)).reshape((-1,3)).copy()
                if len(e)!=ny or not all(np.isfinite(f).all() for f in (e,h)):raise ValueError('Unexpected native E/H field grid.')
                measured.update(e=e,h=h,vg=float(solver.compute_one_group_velocity_component(mp.Vector3(1,0,0),band)))
            parity=mp.ODD_Z if pol=='TE' else mp.EVEN_Z
            k=ms.find_k(parity,freq,order+1,order+1,mp.Vector3(1,0,0),1e-9,
                        a['analytic_neff'][j,order]*freq,nc*freq,n*freq)[0]
            # A one-band find_k callback in the Meep 1.35 MPB binding is numbered from 1 even
            # for band_min > 1. Re-solve at the returned k, then pick the true band.
            ms.k_points=[mp.Vector3(k,0,0)];ms.num_bands=order+1
            ms.run_parity(parity,True)
            if abs(float(ms.freqs[order])-freq)>1e-8*freq:raise ValueError('Native band frequency differs from the requested wavelength.')
            capture(ms,order+1)
            e,h=measured['e'],measured['h'];scalar=e[:,2] if pol=='TE' else h[:,2]
            ref=a['analytic_profile'][j,order];proj=np.vdot(ref*weight,scalar)*dy
            flux=.5*np.real(np.sum(np.cross(e,h.conj())[:,0]))*dy
            if not flux>0 or abs(proj)<1e-10 or measured['vg']<=0:raise ValueError('Native MPB mode has unresolved forward power, group velocity or parity gauge.')
            factor=np.exp(-1j*np.angle(proj))/np.sqrt(flux)
            e*=factor;h*=factor
            norm=np.sqrt(np.sum(abs(scalar)**2*weight)*dy);scalar=scalar/norm
            overlap=float(abs(np.vdot(ref*weight,scalar)*dy)**2)
            a['electric'][j,order]=e;a['magnetic'][j,order]=h;scalars[order]=scalar
            a['power'][j,order]=.5*np.real(np.sum(np.cross(e,h.conj())[:,0]))*dy
            a['profile_overlap'][j,order]=overlap;a['neff'][j,order]=float(k/freq);a['group_index'][j,order]=1/measured['vg']
            a['computed'][j,order]=True
            pass_gates=(abs(a['neff'][j,order]-a['analytic_neff'][j,order])<=.001 and
                        abs(a['group_index'][j,order]-a['analytic_group_index'][j,order])<=.003 and
                        overlap>=.999 and abs(a['power'][j,order]-1)<=1e-10)
            a['qualified'][j,order]=pass_gates;codes[order]='resolved' if pass_gates else 'analytic comparison outside tolerance'
        for u,p in scalars.items():
            for v,q in scalars.items():a['profile_gram'][j,u,v]=np.vdot(p*weight,q)*dy
            if any(abs(a['profile_gram'][j,u,v])**2>.0001 for v in scalars if v!=u):
                a['qualified'][j,u]=False;codes[u]='native profiles outside orthogonality tolerance'
        reasons.append(codes);timing.append(time.perf_counter()-tic)
    np.savez_compressed(output/'arrays.npz',**a)
    elapsed=time.perf_counter()-started
    return dict(solver='mpb',device='cpu',actual_device='CPU / MPB',device_name='CPU / MPB',dimensions='1D transverse',
        field_component='Ez' if pol=='TE' else 'Hz',normalization='Forward time-averaged Poynting integral = 1 per unit invariant width.',
        phase_convention='exp(+i beta x - i omega t), positive projection onto the analytic parity profile.',
        source={'type':'Source-free Maxwell eigenproblem'},boundaries={'y':'Finite periodic cladding','x':'Infinite propagation direction','z':'Invariant'},
        precision='complex128',timings={'synchronized_solver_wall_s':elapsed,'seconds_by_wavelength':timing},
        geometry_summary=model,reasons=reasons,versions={'meep':mp.__version__,'mpb':'.'.join(map(str,mpb.__version__)),'numpy':np.__version__},total_seconds=elapsed,
        seconds_by_wavelength=timing,cutoff_wavelength_um=[None]+[2*d*math.sqrt(n*n-nc*nc)/i for i in range(1,m)],
        tail_limit=TAIL_LIMIT,polarization=pol)


def read_modes(output,config,metadata):
    from .archive_io import open_artifact
    with open_artifact(Path(output)/'arrays.npz') as stream,np.load(stream,allow_pickle=False) as raw:
        a={k:raw[k] for k in raw.files}
    W,M=len(config['wavelength_um']),config['mode_count'];model=physical(config['geometry'],SimpleNamespace(**config));N=model['grid_cells']
    if not np.array_equal(a['wavelength_um'],config['wavelength_um']) or not np.array_equal(a['order'],np.arange(M)):
        raise ValueError('Native modal wavelength or order coordinates changed.')
    if not np.allclose(a['y_um'],np.arange(N)*model['span_um']/N-model['span_um']/2,rtol=0,atol=1e-13):
        raise ValueError('Native transverse coordinates changed.')
    solved=a['computed'];qualified=a['qualified']
    if solved.dtype!=bool or qualified.dtype!=bool or solved.shape!=(W,M) or qualified.shape!=(W,M) or np.any(qualified&~solved):
        raise ValueError('Invalid modal qualification masks.')
    for k in ('neff','group_index','profile_overlap','power'):
        if a[k].shape!=(W,M) or not np.isfinite(a[k][solved]).all() or not np.isnan(a[k][~solved]).all():
            raise ValueError('Native modal scalars are inconsistent with the computed modes.')
    for k in ('electric','magnetic'):
        f=a[k]
        if f.dtype!=np.complex128 or f.shape!=(W,M,N,3) or not np.isfinite(f[solved]).all() or not np.isnan(f[~solved]).all():
            raise ValueError('Native modal-vector fields and branch masks disagree.')
    dy=model['span_um']/N;idx=config['cladding_index']
    weights=np.where(abs(a['y_um'])<model['thickness_um']/2,model['core_index']**-2,idx**-2) if config['polarization']=='TM' else np.ones(N)
    n,nc,d,L=[model[k] for k in ('core_index','cladding_index','thickness_um','span_um')]
    expected_cutoffs=[None]+[2*d*math.sqrt(n*n-nc*nc)/order for order in range(1,M)]
    if metadata.get('cutoff_wavelength_um')!=expected_cutoffs or metadata.get('tail_limit')!=TAIL_LIMIT:
        raise ValueError('Stored cutoff or cladding criterion differs from the open-slab model.')
    if len(metadata['reasons'])!=W or any(len(row)!=M for row in metadata['reasons']):
        raise ValueError('The qualification labels have the wrong dimensions.')
    if any(a[k].shape!=(W,M) for k in ('analytic_neff','analytic_group_index','tail')) or a['analytic_profile'].shape!=(W,M,N) or a['profile_gram'].shape!=(W,M,M):
        raise ValueError('Stored analytic or overlap grids have the wrong dimensions.')
    for j,wave in enumerate(config['wavelength_um']):
        for order in range(M):
            root=dispersion(wave,order,n,nc,d,config['polarization'])
            if root is None:
                if (solved[j,order] or metadata['reasons'][j][order]!='cutoff'
                    or not all(np.isnan(a[k][j,order]).all() for k in ('analytic_neff','analytic_group_index','analytic_profile','tail'))):
                    raise ValueError('A cutoff branch carries unsupported modal data.')
                continue
            ne,transverse,decay=root
            ng=analytic_group(wave,order,n,nc,d,config['polarization'])
            tail=math.exp(-decay*(L-d)/2)
            mode=profile(a['y_um'],order,d,transverse,decay)
            mode/=math.sqrt(np.sum(mode**2*weights)*dy)
            if (not np.isclose(ne,a['analytic_neff'][j,order],rtol=0,atol=1e-11) or not np.isclose(ng if ng is not None else np.nan,a['analytic_group_index'][j,order],atol=1e-10,rtol=0,equal_nan=True)
                or not np.allclose(mode,a['analytic_profile'][j,order],atol=1e-10,rtol=0)
                or not np.isclose(tail,a['tail'][j,order],atol=1e-12,rtol=0) or solved[j,order]!=(tail<=TAIL_LIMIT)):
                raise ValueError('Stored modal admission or analytic reference is inconsistent.')
            if not solved[j,order] and metadata['reasons'][j][order]!='insufficient cladding':
                raise ValueError('The unresolved cladding branch has an incorrect qualification label.')
        for order in range(M):
            for other in range(M):
                val=a['profile_gram'][j,order,other]
                if not (solved[j,order] and solved[j,other]):
                    if not np.isnan(val):raise ValueError('A masked branch carries an unsupported overlap.')
                    continue
                f=a['electric' if config['polarization']=='TE' else 'magnetic'][j,...,2]
                u,v=f[order],f[other]
                gram=np.vdot(u*weights,v)/math.sqrt(np.sum(abs(u)**2*weights)*np.sum(abs(v)**2*weights))
                if not np.isclose(gram,val,atol=1e-10,rtol=0):raise ValueError('Stored overlap matrix differs from both measured mode fields.')
    for j,o in zip(*np.nonzero(solved)):
        e,h=a['electric'][j,o],a['magnetic'][j,o];p=.5*np.real(np.sum(np.cross(e,h.conj())[:,0]))*dy
        scalar=e[:,2] if config['polarization']=='TE' else h[:,2];ref=a['analytic_profile'][j,o]
        # Maxwell's transverse relation is exact in uniform material. MPB smooths
        # dielectric boundaries over a subcell, so exclude the interface stencil.
        uniform=abs(abs(a['y_um'])-d/2)>2*dy
        if config['polarization']=='TE':
            residual=h[:,1]+a['neff'][j,o]*scalar
            forbidden=(e[:,:2],h[:,2])
        else:
            eps=np.where(abs(a['y_um'])<d/2,n*n,nc*nc)
            residual=eps*e[:,1]-a['neff'][j,o]*scalar
            forbidden=(h[:,:2],e[:,2])
        peak=float(np.max(abs(scalar)))
        if (np.max(abs(residual[uniform]),initial=0)>.001*peak*max(1,n) or
                any(np.max(abs(v),initial=0)>1e-9*peak for v in forbidden)):
            raise ValueError('The transverse vector mode violates its Maxwell polarization or field relation.')
        norm=np.sqrt(np.sum(abs(scalar)**2*weights)*dy);projection=np.vdot(ref*weights,scalar)*dy/norm
        if not (abs(p-1)<1e-10 and abs(p-a['power'][j,o])<1e-10 and abs(projection.imag)<1e-9 and projection.real>0 and
                abs(abs(projection)**2-a['profile_overlap'][j,o])<1e-9 and idx<a['neff'][j,o]<model['core_index']):
            raise ValueError('Stored vector fields violate forward power, phase gauge or overlap.')
        off=np.delete(abs(a['profile_gram'][j,o])**2,o)
        expected='resolved'
        if (abs(a['neff'][j,o]-a['analytic_neff'][j,o])>.001 or not abs(a['group_index'][j,o]-a['analytic_group_index'][j,o])<=.003
            or a['profile_overlap'][j,o]<.999):expected='analytic comparison outside tolerance'
        if np.any(off>.0001):expected='native profiles outside orthogonality tolerance'
        if qualified[j,o]!=(expected=='resolved') or metadata['reasons'][j][o]!=expected:
            raise ValueError('Reported modal qualification conflicts with measured observables.')
    if metadata['polarization']!=config['polarization'] or metadata['geometry_summary']!=model:
        raise ValueError('Mode measurement and physical configuration differ.')
    return a


def response(output,sample=0,order=0,expected_config=None):
    from .archive_io import open_artifact
    with open_artifact(Path(output)/'metadata.json') as stream:meta=json.load(stream)
    cfg=meta['config']
    if expected_config is not None and expected_config!=cfg:raise ValueError('Saved modal configuration differs from the submission.')
    a=read_modes(output,cfg,meta)
    if sample<0 or sample>=len(a['wavelength_um']) or order<0 or order>=len(a['order']):raise IndexError('Select a native wavelength and modal order.')
    def unit(v):return float(v) if np.isfinite(v) else None
    rows=[]
    for j,w in enumerate(a['wavelength_um']):
        values=[]
        for o in range(len(a['order'])):
            row={k:unit(a[k][j,o]) for k in ('neff','analytic_neff','group_index','analytic_group_index','profile_overlap','power','tail')}
            row.update(order=o,cutoff_um=meta['cutoff_wavelength_um'][o],status=meta['reasons'][j][o],computed=bool(a['computed'][j,o]),qualified=bool(a['qualified'][j,o]),
                beta_rad_per_um=unit(2*np.pi*a['neff'][j,o]/w))
            values.append(row)
        rows.append(values)
    f=None
    if a['computed'][sample,order]:
        e,h=a['electric'][sample,order],a['magnetic'][sample,order]
        f={'y_um':a['y_um'].tolist(),'electric_real':e.real.tolist(),'electric_imag':e.imag.tolist(),'magnetic_real':h.real.tolist(),'magnetic_imag':h.imag.tolist(),
           'analytic_scalar':a['analytic_profile'][sample,order].tolist(),
           'squared_overlaps':[unit(abs(v)**2) for v in a['profile_gram'][sample,order]]}
    return dict(wavelength_um=a['wavelength_um'].tolist(),rows=rows,field=f,selected=dict(sample=sample,order=order),metadata=meta)

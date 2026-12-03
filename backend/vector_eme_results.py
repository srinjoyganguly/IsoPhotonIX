"""Acquire and inspect native full-vector sections, propagation and interface fields."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .archive_io import open_artifact
from .open_vector_modes import guided_vector_section
from .vector_eme import track_modes,vector_network,port_powers_for_drive,section_field
from .vector_eme_geometry import vector_spec


def acquire(cfg,output):
    import scipy
    started=perf_counter();spec=vector_spec(cfg);sections=spec['sections'];waves=cfg['wavelength_um'];p=cfg['mode_count'];aux=cfg.get('auxiliary_mode_count',0);k=p+aux
    incident=np.r_[0:p,k:k+p]
    rows=[];previous=None;arrays={};scattering=[];powers=[];beta_all=[];tracking=[]
    lengths=[q['length_um'] for q in sections]
    for j,wavelength in enumerate(waves):
        bases=[];cache={};stats=[];track=[]
        for i,section in enumerate(sections):
            shape={key:section[key] for key in ('size_um','center_um','index')}
            cache_key=json.dumps(shape,sort_keys=True)
            if cache_key not in cache:
                cache[cache_key]=guided_vector_section(shape,span_um=spec['span_um'],grid=spec['grid'],wavelength_um=wavelength,
                      background_index=spec['background_index'],pml_um=cfg['pml_um'],guess_index=cfg['guess_index'],mode_count=k,allow_reactive=bool(aux),closed_complex_pairs=bool(aux),mirror_sector=cfg.get('mirror_sector'))
            modes=cache[cache_key]
            if previous is not None:
                match=track_modes(previous[i],modes)
                modes=[dict(modes[q],E=modes[q]['E']*np.exp(1j*rot),H=modes[q]['H']*np.exp(1j*rot))
                       for q,rot in zip(match['indices'],match['gauge_rotation'])]
                track.append({name:val for name,val in match.items() if name!='gauge_rotation'})
            if any(m['reactive'] for m in modes[:p]):
                raise ValueError('A requested external mode carries no real forward power; reduce the port modes and use auxiliary modes.')
            bases.append(modes)
            stats.append([dict(**({"transverse_mirror":m["transverse_mirror"]} if "transverse_mirror" in m else {}),**({"open_port_identity":m["open_port_identity"]} if "open_port_identity" in m else {}),auxiliary=mi>=p,normalization='transverse-energy' if m['complex_auxiliary'] else 'unit-reactive-flux' if m['reactive'] else 'unit-forward-power',residual=m['residual'],pml_intensity_fraction=m['pml_fraction'],Ez_intensity_fraction=m['transverse_Ez_fraction']) for mi,m in enumerate(modes)])
        n=vector_network(bases,lengths)
        flux=[port_powers_for_drive(bases,n['S'],ch) for ch in incident];scattering.append(n['S'][np.ix_(incident,incident)]);powers.append([[p['reflection'],p['transmission']] for p in flux])
        betas=np.array([[m['beta'] for m in basis] for basis in bases]);beta_all.append(betas)
        mismatch=n['interface_residuals'][:,incident];tracking.append(track)
        gates=dict(eigen_residual=all(m['residual']<=1e-7 for group in stats for m in group),
                   pml_energy=all(m['pml_intensity_fraction']<=.005 for group in stats for m in group),
                   field_continuity=bool(np.max(mismatch,initial=0)<=.10),
                   passive_ports=all(min(p['reflection'],p['transmission'])>=-1e-8 and p['unaccounted']>=-.02 for p in flux),
                   mode_identity=all(not any(item['ambiguous'][:p]) for item in track))
        rows.append(dict(wavelength_um=wavelength,gates=gates,pass_all=all(gates.values()),modes=stats,
                         native_continuity_residuals=mismatch.tolist(),cascade_condition=n['cascade_condition']))
        if j==cfg['field_wavelength_index']:
            arrays.update(E=np.asarray([[m['E'] for m in basis] for basis in bases]),
                          H=np.asarray([[m['H'] for m in basis] for basis in bases]),
                          forward_left=n['forward_left'][:,:,incident],backward_right=n['backward_right'][:,:,incident])
        previous=bases
    arrays.update(S=np.asarray(scattering),power_rt=np.asarray(powers),beta=np.asarray(beta_all),wavelength_um=np.asarray(waves))
    np.savez_compressed(Path(output)/'arrays.npz',**arrays)
    return dict(solver='vector-eme',device='cpu',actual_device='CPU',device_name='CPU',dimensions='3D piecewise-uniform',
                versions={'numpy':np.__version__,'scipy':scipy.__version__},timings={'total_s':perf_counter()-started},
                grid_shape=spec['grid'],wavelengths=rows,tracking=tracking,reference_planes_x_um=[sections[0]['x0'],sections[-1]['x1']],
                field_reference='Forward E/H power normalized on their native Yee locations. exp(i beta x - i omega t).',
                terminal_power='Signed coherent Poynting flux including modal cross terms.',qualified=all(r['pass_all'] for r in rows))


def read_arrays(folder,cfg,meta):
    spec=vector_spec(cfg);ns=len(spec['sections']);p=cfg['mode_count'];k=p+cfg.get('auxiliary_mode_count',0);ny,nz=spec['grid'];nw=len(cfg['wavelength_um'])
    incident=np.r_[0:p,k:k+p]
    shapes=dict(E=(ns,k,3,ny,nz),H=(ns,k,3,ny,nz),forward_left=(ns,k,2*p),backward_right=(ns,k,2*p),
                S=(nw,2*p,2*p),power_rt=(nw,2*p,2),beta=(nw,ns,k),wavelength_um=(nw,))
    if meta.get('config')!=cfg or meta.get('actual_device')!='CPU':raise ValueError('Stored vector run configuration or target changed.')
    if meta.get('reference_planes_x_um') != [spec['sections'][0]['x0'],spec['sections'][-1]['x1']]:
        raise ValueError('Recorded modal reference planes differ from the physical terminal faces.')
    with open_artifact(Path(folder)/'arrays.npz') as stream:
        import zipfile
        with zipfile.ZipFile(stream) as z:
            if (len(z.infolist())!=len(shapes) or set(z.namelist())!={n+'.npy' for n in shapes} or
                    any(z.getinfo(n+'.npy').file_size>int(np.prod(shape))*16+4096 for n,shape in shapes.items())):
                raise ValueError('Invalid or oversized full-vector field archive.')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as f:
            arrays={name:f[name] for name in shapes}
    if any(a.shape!=shapes[n] or not np.isfinite(a).all() for n,a in arrays.items()):
        raise ValueError('Incomplete finite vector-mode arrays or scattering response.')
    if not np.array_equal(arrays['wavelength_um'],cfg['wavelength_um']):raise ValueError('Saved wavelengths changed.')
    field_index=cfg['field_wavelength_index'];dA=np.prod(spec['span_um'])/(ny*nz)
    bases=[[dict(E=e,H=h,beta=b,dA=dA) for e,h,b in zip(ex,hx,beta)] for ex,hx,beta in zip(arrays['E'],arrays['H'],arrays['beta'][field_index])]
    for modes in bases:
        for ir,m in enumerate(modes):
            e,h=m['E'],m['H'];flux=.5*dA*np.sum((e[1]*h[2].conj()-e[2]*h[1].conj()).real)
            closed_aux=ir>=p and cfg.get('auxiliary_mode_count',0)>0 and m['beta'].imag>1e-6
            if abs(flux-(0. if closed_aux else 1.))>1e-8:
                raise ValueError('Stored vector mode no longer carries its declared real power.')
    network=vector_network(bases,[q['length_um'] for q in spec['sections']])
    if any(not np.allclose(a,b,rtol=1e-8,atol=1e-10) for a,b in [(network['S'][np.ix_(incident,incident)],arrays['S'][field_index]),
            (network['forward_left'][:,:,incident],arrays['forward_left']),(network['backward_right'][:,:,incident],arrays['backward_right'])]):
        raise ValueError('Stored scattering differs from the independent native field reconstruction.')
    physical=[port_powers_for_drive(bases,network['S'],ch) for ch in incident]
    if not np.allclose([[p['reflection'],p['transmission']] for p in physical],arrays['power_rt'][field_index],rtol=1e-9,atol=1e-10):
        raise ValueError('Stored port power differs from the coherent native Poynting flux.')
    return arrays


def response(folder,section=0,channel=0,fraction=.5,*,expected_config=None):
    folder=Path(folder)
    with open_artifact(folder/'metadata.json') as f:meta=json.load(f)
    with open_artifact(folder/'config.json') as f:cfg=json.load(f)
    if expected_config is not None and expected_config!=cfg:raise ValueError('Archived run no longer matches its submitted project.')
    spec=vector_spec(cfg);a=read_arrays(folder,cfg,meta);k=cfg['mode_count']
    if not (0<=section<len(spec['sections']) and 0<=channel<2*k and 0<=fraction<=1):
        raise ValueError('Choose a present section, incident mode and fractional longitudinal position.')
    j=cfg['field_wavelength_index'];length=spec['sections'][section]['length_um']
    modes=[dict(E=e,H=h,beta=b) for e,h,b in zip(a['E'][section],a['H'][section],a['beta'][j,section])]
    e,h=section_field(modes,a['forward_left'][section,:,channel],a['backward_right'][section,:,channel],fraction*length,length)
    # Interpolate staggered transverse electric components onto longitudinal-E nodes for display.
    e[1]=(e[1]+np.roll(e[1],1,axis=0))/2;e[2]=(e[2]+np.roll(e[2],1,axis=1))/2
    ny,nz=spec['grid'];ly,lz=spec['span_um']
    return dict(wavelength_um=a['wavelength_um'].tolist(),S_re=a['S'].real.tolist(),S_im=a['S'].imag.tolist(),
                power_rt=a['power_rt'].tolist(),effective_indices=[[[[v.real,v.imag] for v in row] for row in (values*w/(2*np.pi))] for w,values in zip(a['wavelength_um'],a['beta'])],
                status=meta['wavelengths'],tracking=meta['tracking'],qualified=meta['qualified'],section=section,input_channel=channel,
                reference_planes_x_um=meta['reference_planes_x_um'],field_reference=meta['field_reference'],
                x_um=spec['sections'][section]['x0']+fraction*length,y_um=((np.arange(ny)/ny-.5)*ly).tolist(),
                z_um=((np.arange(nz)/nz-.5)*lz).tolist(),electric_intensity=np.sum(abs(e)**2,axis=0).T.tolist())

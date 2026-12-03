"""Reconstruct physical face coefficients independently from both windows of the Meep E/H line receivers."""
from pathlib import Path
import hashlib
import json
import io
import subprocess
import zipfile
import numpy as np
from qualify_fabricated_circuit import ROOT,load,sha
from periodic_receipt import check_periodic_receiver,VECTOR_RECEIVER


def coefficients(d,k):
    return np.array(d[k+'_real'])+1j*np.array(d[k+'_imag'])


def native_spectrum(d):
    a={'orders':np.asarray(d['orders']),'wavelength_um':np.asarray(d['wavelength_um'])}
    drift=np.max([s['dft_drift'] for s in d['stages'].values()],axis=0)
    a['valid_bin']=(drift<=1e-4)&(abs(1-np.asarray(d['flux_R'])-np.asarray(d['flux_T']))<=.005)
    for k in ('r','t'):
        a[k]=coefficients(d,k);a['power_'+k]=np.asarray(d['order_'+k.upper()])
    return a


def check_window(folder,name,mesh,d,cfg):
    p=folder/f'{name}-nx{mesh}-capture.json';proof=load(p)
    raw=folder/f'{name}-nx{mesh}-windows.npz'
    if (sha(raw)!=proof['windows_sha256'] or sha(p.with_name(f'{name}-nx{mesh}.json'))!=proof['receiver_sha256']
            or proof['capture_source_sha256']!=sha(ROOT/'scripts/measure_fdfd_meep.py')
            or proof['receiver_source_sha256']!=VECTOR_RECEIVER):raise ValueError('Independent raw optical capture identity failed.')
    order=np.asarray(d['orders']);wl=np.asarray(d['wavelength_um']);period=cfg['period_um']
    field=[];flux=[];max_drift=0.
    with np.load(raw,allow_pickle=False) as data:
        for stage,role in enumerate(('reference','device')):
            frames=[]
            for window in (0,1):
                prefix=f'stage{stage}_window{window}_';planes=[]
                for side in (0,1):
                    x=data[prefix+f'x{side}'];weights=data[prefix+f'w{side}']
                    h=np.exp(-2j*np.pi*order[:,None]*x/period)
                    if not np.isclose(weights.sum(),period,atol=1e-12):raise ValueError('Native receiver quadrature did not span one period.')
                    planes.append([np.einsum('wx,x,mx->wm',data[prefix+f'{comp}{side}'],weights,h)/sum(weights) for comp in ('E','H')])
                frames.append(np.asarray(planes))
            final=frames[-1];native=d['native_modal_fields'][role]
            prior=frames[0]
            drift=np.max(np.max(abs(final-prior),axis=(0,3))/np.max(abs(final),axis=(0,3)),axis=0)
            if not np.allclose(final,np.asarray(native['real'])+1j*np.asarray(native['imag']),rtol=1e-12,atol=1e-12):
                raise ValueError('Measured harmonic projection disagrees with independently integrated line data.')
            if not np.allclose(drift,d['stages'][role]['dft_drift'],rtol=1e-6,atol=1e-13):
                raise ValueError('Independent window drift differs from native DFT receipt.')
            max_drift=max(max_drift,float(drift.max()));field.append(final)
            flux.append(data[f'stage{stage}_window1_flux'])
    places=d['physical_planes_um'];k=2*np.pi/wl[:,None];q=np.sqrt(1-(order[None,:]*wl[:,None]/period)**2+0j)
    mid=np.flatnonzero(order==0).item()
    def amplitude(v,forward):
        E,H=v;return (E+(1 if forward else -1)*H/q)/2
    inc=amplitude(field[0][0],True)[:,mid,None]*np.exp(1j*k*(places['front']-places['incident_monitor']))
    reflected=amplitude(field[1][0]-field[0][0],False)*np.exp(-1j*k*q*(places['front']-places['incident_monitor']))/inc
    transmitted=amplitude(field[1][1],True)*np.exp(-1j*k*q*(places['transmission_monitor']-places['rear']))/inc
    max_error=max(float(abs(v-coefficients(d,k)).max()) for k,v in [('r',reflected),('t',transmitted)])
    reconstructed=[-flux[1][0]/flux[0][0],flux[1][1]/flux[0][0]]
    flux_error=float(np.max(abs(np.asarray(reconstructed)-np.asarray([d['flux_R'],d['flux_T']]))))
    if max_error>1e-11 or flux_error>1e-11:raise ValueError('Native face coefficients or independent signed flux differ.')
    return {'windows_sha256':sha(raw),'maximum_reconstructed_complex_difference':max_error,'maximum_independent_flux_difference':flux_error,
            'largest_relative_dft_change':max_drift,'max_signed_flux_closure_error':float(max(abs(1-reconstructed[0]-reconstructed[1])))}


def references(base,protocol_path):
    protocol=load(protocol_path);asym=protocol['controls']['asymmetric'];records={};samples={}
    for n in asym['meep_normal_meshes']:
        folder=base/'meep'/('long' if (base/'meep/long'/f'fdfd-asymmetric-nx{n}.json').exists() else 'primary')
        p=folder/f'fdfd-asymmetric-nx{n}.json';d=load(p)
        check_periodic_receiver(d,sha(protocol_path),case=asym['id'],wavelength_um=asym['wavelength_um'],period_um=asym['period_um'],
            thickness_um=sum(l['thickness_um'] for l in asym['layers']),top_index=1.,polarization='TE',mesh=n,
            windows=([160,40],[320,80]),implementation=VECTOR_RECEIVER)
        w=check_window(folder,asym['id'],n,d,asym)
        records[str(n)]={**w,'raw_receiver_sha256':sha(p),'stages':d['stages'],'reference_planes_um':d['physical_planes_um'],
            'meep_version':d['meep_version'],'native_mesh':d['grid_xy'],'native_order_power_R':d['order_R'],'native_order_power_T':d['order_T'],
            'source_sha256':d['implementation_sha256'],'capture_sha256':sha(folder/f'fdfd-asymmetric-nx{n}-capture.json')}
        records[str(n)]['face_spectrum']={k:d[k] for k in ('orders','wavelength_um','r_real','r_imag','t_real','t_imag','flux_R','flux_T')}
        if n==max(asym['meep_normal_meshes']):samples['asymmetric']=(native_spectrum(d),np.array([d['flux_R'],d['flux_T']]))
    p,d=historic(256)
    samples['historical_multiorder']=(native_spectrum(d),np.array([d['flux_R'],d['flux_T']]))
    records['historical']={'file':p.name,'raw_receiver_sha256':historic_sha(256),'source_sha256':d['implementation_sha256'],'mesh':d['grid_xy'],
                           'stages':d['stages'],'planes_um':d['physical_planes_um'],'meep_version':d['meep_version']}
    return samples,records



def historic(mesh):
    p=ROOT/f'datasets/periodic-te/multiorder-fine/multiorder-nx{mesh}.json'
    if p.is_file():
        raw=p.read_bytes()
    else:
        spec='847635a6e9aac9844095917613d93f210555ee5a:docs/verification/fdfd-historical-meep.zip'
        archive=subprocess.run(['git','show',spec],cwd=ROOT,capture_output=True)
        if archive.returncode:
            raise FileNotFoundError(f'Place the registered historical receiver at {p} or run from a full project checkout.')
        if hashlib.sha256(archive.stdout).hexdigest()!='f7725bdb9662b2f8d450dd79aa9d17b7b564f7c915a7941ab6e5a825bcae71a0':
            raise ValueError('Historical two-mesh receiver archive failed verification.')
        with zipfile.ZipFile(io.BytesIO(archive.stdout)) as z:raw=z.read(p.name)
    d=json.loads(raw)
    index=load(ROOT/'docs/verification/periodic-te-native.json')['studies']['multiorder']['registered_refinement']['native']
    row=next(r for r in index if r['file']==p.name)
    if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Native multiorder raw receipt differs from published SHA.')
    check_periodic_receiver(d,sha(ROOT/'docs/verification/periodic-te-protocol.json'),case='multiorder',
        wavelength_um=[1.5,1.525,1.55,1.575,1.6],period_um=2.5,thickness_um=.3,top_index=1.,polarization='TE',mesh=mesh,
        windows=([160,40],),implementation=VECTOR_RECEIVER)
    return p,d


def historic_sha(mesh):
    index=load(ROOT/'docs/verification/periodic-te-native.json')['studies']['multiorder']['registered_refinement']['native']
    return next(r['sha256'] for r in index if r['file']==f'multiorder-nx{mesh}.json')

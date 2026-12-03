"""Independent registered analytic, time-domain and Fourier checks of periodic Helmholtz finite differences."""
import argparse
from pathlib import Path
import numpy as np
from qualify_fabricated_circuit import ROOT,load,save,sha

PROTOCOL=ROOT/'docs/verification/fdfd-periodic-protocol.json'
DIGEST='7103098017470d2d12b304bba04364d88ab41fcaf589fb0d0127cc1cbd07bf88'
PRIMARY=ROOT/'docs/verification/periodic-te-protocol.json'
GRIDS=(32,64,128)


def cases():
    controls=load(PROTOCOL)['controls']
    for name in ('uniform','transparent','asymmetric','historical_multiorder'):
        c=controls[name]
        if name=='historical_multiorder':
            legacy=load(PRIMARY)
            old=next(row for row in legacy['cases'] if row['id']==c['case'])
            c={**c,**old}
            layers=[dict(thickness_um=c['etch_um'],ridge_index=c['ridge_index'],groove_index=c['groove_index'],fill=c['fill'],centre_fraction=0.)]
        elif name=='asymmetric':
            layers=[dict(thickness_um=l['thickness_um'],ridge_index=c['ridge_index'],groove_index=c['groove_index'],
                         fill=l['width_um']/c['period_um'],centre_fraction=l['x_um']/c['period_um']) for l in c['layers']]
        else:layers=[{k:c[k] for k in ('thickness_um','ridge_index','groove_index','fill','centre_fraction')}]
        for theta in c['incidence_deg']:
            for offset in ([0.,c['translation_fraction']] if name=='asymmetric' else [0.]):
                cfg={'schema_version':16,'study_type':'periodic-fdfd','solver':'fdfd','device':'cpu',
                     'period_um':c['period_um'],'top_index':c['top_index'],'bottom_index':c['bottom_index'],
                     'layers':[{**l,'centre_fraction':(l['centre_fraction']+offset+.5)%1-.5} for l in layers],
                     'incidence_deg':float(theta),'wavelength_um':c['wavelength_um'],'field_wavelength_index':0}
                yield name,theta,offset,cfg


def label(name,theta,shift,n):
    return f'{name}-angle{theta}-shift{shift:g}-nx{n}'


def acquire(state,refinement=False):
    import scipy
    from backend.fdfd_periodic import solve_periodic
    state.mkdir(exist_ok=True,parents=True)
    source={k:sha(ROOT/'backend'/(k+'.py')) for k in ('fdfd_periodic','fdfd_project','periodic','periodic_project')}
    save(state/'fdfd-sources.json',source)
    frozen=state/'source'
    frozen.mkdir(exist_ok=True)
    for name,h in source.items():
        dest=frozen/(name+'.py')
        if not dest.exists():
            with dest.open('xb') as out:out.write((ROOT/'backend'/dest.name).read_bytes())
        if sha(dest)!=h:raise ValueError('The frozen independent source snapshot changed.')
    for name,theta,shift,base in cases():
        if refinement and (name not in ('asymmetric','historical_multiorder') or theta!=0):continue
        for n in ((160,192) if refinement else GRIDS):
            case=label(name,theta,shift,n);folder=state/case;folder.mkdir(exist_ok=True)
            cfg={**base,'cells_per_period':n}
            save(folder/'config.json',cfg)
            if (folder/'receipt.json').exists():
                receipt=load(folder/'receipt.json')
                if sha(folder/'arrays.npz')!=receipt['arrays_sha256']:raise ValueError('Earlier native arrays differ.')
                continue
            a,d=solve_periodic(cfg)
            with (folder/'arrays.npz').open('xb') as f:np.savez_compressed(f,**a)
            save(folder/'receipt.json',{'diagnostics':d,'arrays_sha256':sha(folder/'arrays.npz'),'config_sha256':sha(folder/'config.json'),
                'numpy':np.__version__,'scipy':scipy.__version__,'placement':'CPU / SciPy sparse direct','source':source})
            print(case,a['valid_bin'].tolist(),round(d['total_seconds'],3),flush=True)


def exterior(cfg,w,orders):
    kx=cfg['top_index']*np.sin(np.deg2rad(cfg['incidence_deg']))+w*orders/cfg['period_um']
    incident=cfg['top_index']*np.cos(np.deg2rad(cfg['incidence_deg']))
    return [np.sqrt(idx**2-kx**2+0j) for idx in (cfg['top_index'],cfg['bottom_index'])],incident


def analytic(cfg,orders):
    w=np.array(cfg['wavelength_um']);p=orders==0;idx=cfg['layers'][0]['ridge_index']
    s=cfg['top_index']*np.sin(np.deg2rad(cfg['incidence_deg']))
    q=np.sqrt(np.array([cfg['top_index'],idx,cfg['bottom_index']])**2-s*s)
    r01=(q[0]-q[1])/(q[0]+q[1]);r12=(q[1]-q[2])/(q[1]+q[2])
    e=np.exp(2j*np.pi*q[1]*cfg['layers'][0]['thickness_um']/w)
    t0=(2*q[0]/(q[0]+q[1]))*(2*q[1]/(q[1]+q[2]))*e/(1+r01*r12*e**2)
    r0=(r01+r12*e**2)/(1+r01*r12*e**2)
    a={'orders':orders,'wavelength_um':w,'valid_bin':np.ones(len(w),bool)}
    for key,v,weight in [('r',r0,1.),('t',t0,q[2]/q[0])]:
        a[key]=v[:,None]*p;a['power_'+key]=abs(a[key])**2*weight
    return a


def fourier(cfg,h):
    from backend.periodic import solve_periodic
    native={k:v for k,v in cfg.items() if k not in ('schema_version','study_type','solver','cells_per_period')}
    native.update(half_orders=h,field_wavelength_index=0)
    result=solve_periodic(native);rows=result['samples']
    a={'orders':np.asarray(result['orders']),'wavelength_um':np.asarray(native['wavelength_um']),'valid_bin':np.array([r['valid'] for r in rows])}
    if not a['valid_bin'].all():raise ValueError('Independent Fourier solver reports an unresolved sample.')
    for k in ('r','t'):
        a[k]=np.array([np.array(r[k+'_real'])+1j*np.array(r[k+'_imag']) for r in rows])
        a['power_'+k]=np.array([r['order_'+k.upper()] for r in rows])
    return a


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',required=True,type=Path,help='directory for native arrays and source snapshots')
    p.add_argument('--refinement',action='store_true')
    args=p.parse_args()
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Independent protocol has changed.')
    if args.refinement and sha(PROTOCOL.with_name('fdfd-periodic-refinement-protocol.json'))!='337e75861af82c5eeaa758bd777e2ebbf3d395a4d93587a92b3b920af055a5b4':
        raise ValueError('Additional refinement protocol has changed.')
    acquire(args.state,args.refinement)

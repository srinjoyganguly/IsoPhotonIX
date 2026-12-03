"""Check saved native sweep channels against independent field/flux projections and the filed examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def finite(path, native, selected):
    with np.load(path/'sparameters.npz') as a:
        valid=a['valid_bin']
        assert np.array_equal(valid,[r['valid'] for r in selected])
        c=a['outgoing_amplitude'][:,1,0]/a['incident_amplitude'][:,0]
        actual=np.array([complex(r['real'],r['imag']) for r in selected if r['valid']])
        error=float(np.max(abs(actual-c[valid])))
        power=float(np.max(abs(abs(c[valid])**2-np.array([r['power'] for r in selected if r['valid']]))))
        assert np.array_equal(a['wavelength_um'],[r['wavelength_um'] for r in selected])
        for r,amplitude in zip(selected,c):
            if r['phase_valid']:
                assert abs(np.angle(np.exp(1j*r['phase_rad'])*np.conj(amplitude)))<1e-12
        assert error<2e-5 and power<2e-5
    return {'maximum_complex_ratio_error':error,'maximum_power_error':power,'valid_bins':int(valid.sum()),
            'stages':{k:{f:v.get(f) for f in ('time_steps','total_seconds','settled')} for k,v in native['settlement'].items()},
            'planes_um':[native['ports'][p] for p in ('port_1_x_um','port_2_x_um')],'native_wall_s':native['total_seconds']}


def grating(path, native, selected, coordinates):
    c=native['config']
    with np.load(path/'arrays.npz') as data:
        x=data['x_um'][:-1];basis=data['orders']
        wl=float(data['wavelength_um'][0])
        k0=2*np.pi/wl;angle=np.deg2rad(c['incidence_deg'])
        ku=c['top_index']*np.sin(angle)+basis*wl/c['period_um']
        project=np.exp(-1j*k0*ku[:,None]*x)
        incident=np.exp(1j*k0*c['top_index']*np.sin(angle)*x)
        r=(project@(data['magnetic'][0,:-1]-incident))/len(x)
        t=(project@data['magnetic'][-1,:-1])/len(x)
        err=float(max(np.max(abs(r-data['r'][0])),np.max(abs(t-data['t'][0]))))
        theta1=np.sqrt(np.maximum(c['bottom_index']**2-ku**2,0))
        power=abs(t)**2*theta1/(c['top_index']*np.cos(angle))*(c['top_index']/c['bottom_index'])**2
        power_error=float(np.max(abs(power-data['power_t'][0])))
        signed=np.flatnonzero(basis==-1).item()
        assert len(selected)==1 and selected[0]['valid'] and selected[0]['wavelength_um']==wl
        assert abs(selected[0]['power']-power[signed])<1e-10
        assert abs(complex(selected[0]['real'],selected[0]['imag'])-t[signed])<1e-10
        assert abs(np.angle(np.exp(1j*selected[0]['phase_rad'])*t[signed].conjugate()))<1e-10
        assert err<1e-9 and power_error<1e-10
        item={'signed_basis_count':len(basis),'maximum_exit_entrance_field_projection_error':err,'maximum_normal_power_projection_error':power_error}
        if coordinates==[0,.519]:
            source=json.loads((ROOT/'docs/verification/periodic-tm-blazed-protocol.json').read_bytes())['sources'][0]
            tested=[np.flatnonzero(basis==o).item() for o in source['orders']]
            delta=power[tested]-source['T_p_measured']
            item['vendor']=dict(name='Tidy3D',orders=source['orders'],per_order_difference=delta.tolist(),
                                maximum=float(np.max(abs(delta))),rms=float(np.mean(delta**2)**.5))
            assert item['vendor']['maximum']<=.005 and item['vendor']['rms']<=.002
        return item


def qualify(report,store):
    measured=[]
    assert report['complete'] and len(report['cases'])==report['count']
    for row in report['cases']:
        path=store/row['job_id'];native=json.loads((path/'metadata.json').read_bytes())
        cfg=native['config'];assert cfg==json.loads((path/'config.json').read_bytes())
        if cfg['study_type']=='periodic-tm':
            result=grating(path,native,row['samples'],row['coordinates'])
        else:
            assert cfg['study_type']=='waveguide-ports-3d'
            result=finite(path,native,row['samples'])
        result.update(job=row['job_id'],coordinates=row['coordinates'],cfg=row['config_sha256'],
                      arrays_sha256=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest())
        measured.append(result)
    return {'request_id':report['request_id'],'plan_sha256':report['plan_sha256'],'solver':report['solver'],
            'device':report['device'],'case_count':report['count'],'cases':measured}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path);parser.add_argument('runs',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    value=qualify(json.loads(args.report.read_bytes()),args.runs)
    args.output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print([(r['coordinates'],r.get('vendor',{}).get('maximum')) for r in value['cases']])

"""Cross-check the installed convergence report against raw complex diffraction arrays and the registered optical references."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get(base, path):
    with urlopen(base+path, timeout=120) as stream:
        return json.load(stream)


def check(state, tickets, port, device):
    base = f'http://127.0.0.1:{port}'
    registered = ROOT/'docs/verification/diffraction-basis-protocol.json'
    vendor = json.loads((ROOT/'docs/verification/periodic-tm-blazed-protocol.json').read_bytes())['sources'][0]
    receipt = {'schema':'isophotonix-basis-qualification-v1','protocol_sha256':hashlib.sha256(registered.read_bytes()).hexdigest(),
               'device':device, 'controls':{}}
    for name in (['uniform','multiorder'] if device == 'cpu' else ['multiorder']):
        tag = json.loads((tickets/(name+'-'+device+'.json')).read_bytes())
        path = '/api/analysis/project-sweeps/'+tag['request_id']+'/basis-convergence'
        report = get(base,path)
        assert report['device']==device and report['complete']
        levels = []; native = []
        for info in report['cases']:
            folder = state/'runs'/info['job_id']
            raw = folder/'arrays.npz'
            assert hashlib.sha256(raw.read_bytes()).hexdigest() == info['array_sha256']
            with np.load(raw,allow_pickle=False) as arrays:
                native.append({k:arrays[k] for k in ('wavelength_um','orders','r','t','power_r','power_t','valid_bin')})
            cfg = json.loads((folder/'config.json').read_bytes())
            assert cfg['half_orders']==info['half_orders'] and cfg['device']==device
            levels.append(info['half_orders'])
        assert levels == tag['levels']
        checks=[]
        for i,pair in enumerate(report['pairs']):
            low,high=native[i:i+2]
            delta_power=[];delta_phase=[]
            for j,w in enumerate(low['wavelength_um']):
                for order in low['orders']:
                    for port_key,index in [('r',cfg['top_index']),('t',cfg['bottom_index'])]:
                        if abs(order*w/cfg['period_um'])>=index:continue
                        a=int(np.nonzero(low['orders']==order)[0][0]); b=int(np.nonzero(high['orders']==order)[0][0])
                        p1,p2=low['power_'+port_key][j,a],high['power_'+port_key][j,b]
                        delta_power.append(abs(p2-p1))
                        if min(p1,p2)>.01:
                            angle=np.angle(high[port_key][j,b])-np.angle(low[port_key][j,a])
                            delta_phase.append(abs((angle+np.pi)%(2*np.pi)-np.pi))
            assert abs(max(delta_power)-pair['maximum_power_change']['value'])<1e-12
            assert abs(max(delta_phase)-pair['maximum_eligible_phase_change_rad']['value'])<1e-12
            checks.append(dict(levels=pair['half_orders'],power=max(delta_power),phase_rad=max(delta_phase),status=pair['status'],
                               weak_phase=pair['channel_counts']['weak_both'],floor_crossings=pair['channel_counts']['crossed_phase_floor']))
        result=dict(request_id=tag['request_id'],plan_sha256=report['plan_sha256'],status=report['status'],
                    recommended_half_orders=report['recommended_half_orders'],pairs=checks,acquisitions=report['cases'])
        fine=native[-1]
        if name=='uniform':
            n=2.;z=np.exp(2j*np.pi*n*.18/fine['wavelength_um']);interface=(1-n)/(1+n)
            ref=interface*(1-z**2)/(1-interface**2*z**2)
            trans=(1-interface**2)*z/(1-interface**2*z**2)
            column=levels[-1]
            err=max(np.max(abs(fine['t'][:,column]-trans)),np.max(abs(fine['r'][:,column]-ref)))
            assert err<1e-10 and report['status']=='passed'
            result['analytic_complex_error']=float(err)
        else:
            indices=[int(np.flatnonzero(fine['orders']==order)[0]) for order in vendor['orders']]
            powers=fine['power_t'][0,indices]
            residual=powers-np.asarray(vendor['T_p_measured'])
            result['public_transmitted_orders']=vendor['orders']
            result['public_powers']=vendor['T_p_measured']
            result['fine_transmitted_powers']=powers.tolist()
            result['max_abs_public_power_difference']=float(max(abs(residual)))
            strict=get(base,path+'?absolute_power=1e-12&phase_rad=1e-10')
            assert strict['status']=='failed' and strict['recommended_half_orders'] is None
            result['strict_reanalysis_status']=strict['status']
        receipt['controls'][name]=result
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--tickets',type=Path,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--device',choices=['cpu','gpu'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=check(a.state,a.tickets,a.port,a.device)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print({k:(v['status'],v['recommended_half_orders']) for k,v in r['controls'].items()})


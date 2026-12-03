"""Measure full-vector scattering against exact propagation, Fresnel and basis-size controls."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from backend.vector_eme import vector_network,port_powers
from measure_open_vector_modes import acquire,CORE,CLAD


def solve(root,key,section,params):
    row=acquire(root,key,section,params)
    with np.load(root/key/'fields.npz',allow_pickle=False) as a:
        return [dict(E=e,H=h,beta=b,n_eff=complex(*m['n_eff']),dA=np.prod(params['span_um'])/np.prod(params['grid']))
                for e,h,b,m in zip(a['E'],a['H'],a['beta'],row['modes'])]


def run(root,projection):
    root.mkdir(parents=True,exist_ok=True);out={}
    base=dict(span_um=[2.,2.],grid=[24,24],pml_um=0.,wavelength_um=1.55,background_index=[1.,0.],mode_count=2)
    def uniform(n,k):
        return solve(root,f'homogeneous-{n}-{k}',{'index':[n,k],'size_um':[None,None]},base|dict(guess_index=n+.01))
    m=uniform(1.7,.002);k=2
    for label,bases,lengths in [('uniform',[m],[20.]),('split',[m,m],[7.,13.])]:
        s=vector_network(bases,lengths,projection=projection);S=s['S'];t=np.exp(1j*(2*np.pi/1.55)*complex(1.7,.002)*20)
        expected=np.block([[np.zeros((k,k)),np.eye(k)*t],[np.eye(k)*t,np.zeros((k,k))]])
        out[label]=dict(max_complex_error=float(abs(S-expected).max()),power=port_powers(bases,S),
                        analytic_power=float(abs(t)**2),max_interface_residual=float(s['interface_residuals'].max(initial=0)))
    left,right=uniform(1.5,0.),uniform(2.,0.)
    f=vector_network([left,right],[0.,0.],projection=projection);power=port_powers([left,right],f['S'])
    out['fresnel']=dict(power=power,exact_R=((2.-1.5)/(2.+1.5))**2,exact_T=4*1.5*2/(1.5+2)**2,
                        max_residual=float(f['interface_residuals'].max()))
    level={}
    for r in [24,32]:
        p=base|dict(grid=[3*r,3*r],span_um=[3.,3.],mode_count=4,background_index=[CLAD,0.],guess_index=CORE+.02)
        a=solve(root,f'step-r{r}-w050',{'index':[CORE,0.],'size_um':[.5,.22]},p)
        b=solve(root,f'step-r{r}-w046',{'index':[CORE,0.],'size_um':[.46,.22]},p)
        for retained in (2,4):
            bases=[a[:retained],b[:retained]]
            n=vector_network(bases,[20.,20.],projection=projection);s=n['S'];powers=port_powers(bases,s)
            level[f'r{r}-m{retained}']=dict(principal_T=float(abs(s[retained,0])**2),powers=powers,
                    principal_reverse_T=float(abs(s[0,retained])**2),principal_continuity=float(n['interface_residuals'][0,0]),
                    all_interface_residuals=n['interface_residuals'].tolist(),principal_phase_rad=float(np.angle(s[retained,0])),
                    n_eff=[[float(q['n_eff'].real) for q in modes] for modes in bases])
    out['finite_strip_step']=level
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--projection',choices=['reciprocal','reciprocal-reverse','field-least-squares'],default='reciprocal');a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=run(a.root,a.projection)
    a.output.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n')

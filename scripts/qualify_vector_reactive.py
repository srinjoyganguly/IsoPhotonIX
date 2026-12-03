"""Qualify below-cutoff auxiliary modes and their influence on finite-height junction fields."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from backend.vector_eme import vector_network,port_power,section_field
from backend.open_vector_modes import solve_vector_section
from measure_open_vector_modes import CORE,CLAD,acquire


def controls():
    k0=2*np.pi/1.55;nx=16;span=1.;dy=span/nx
    raw=solve_vector_section(dict(index=[1.,0.],size_um=[None,None]),span_um=[1.,1.],grid=[nx,nx],
         wavelength_um=1.55,background_index=[1.,0.],pml_um=0.,guess_index=1.01,mode_count=10,allow_reactive=True)
    values=[]
    discrete=np.sqrt((2*np.sin(np.pi/nx)/dy)**2-k0**2)
    for m in raw:
        if not m['reactive']:continue
        e,h=m['E'],m['H'];flux=.5*m['dA']*np.sum(e[1]*h[2].conj()-e[2]*h[1].conj())
        values.append(dict(beta_im_per_um=m['beta'].imag,real_power=float(flux.real),reactive_flux=float(flux.imag)))
    if not values or max(abs(v['beta_im_per_um']-discrete) for v in values)>1e-8 or any(abs(abs(v['reactive_flux'])-1)>1e-8 or abs(v['real_power'])>1e-8 for v in values):
        raise ValueError('Native evanescent uniform harmonic failed discrete dispersion or independent reactive normalization.')
    q=1.5*k0;height=.23;phase=np.cos(2*np.pi*np.arange(12)/12)[:,None]*np.ones((1,8))
    def mode(n):
        beta=np.sqrt(complex((n*k0)**2-q*q));e=np.zeros((3,*phase.shape),complex);h=e.copy();e[2]=phase;h[1]=-beta*phase/k0
        flux=.5*np.sum(-e[2]*h[1].conj());norm=np.sqrt(abs(flux))
        return dict(beta=beta,E=e/norm,H=h/norm,dA=1.,n_eff=beta/k0)
    high,low=mode(2.25),mode(1.);h0=high['beta']/k0;h1=low['beta']/k0;z=np.exp(1j*low['beta']*height)
    # Left origin and right reference plane, four tangential field equations.
    matrix=np.array([[1,-1,-1,0],[-h0,-h1,h1,0],[0,z,1/z,-1],[0,h1*z,-h1/z,-h0]])
    r,_,_,t=np.linalg.solve(matrix,[-1,-h0,0,0])
    network=vector_network([[high],[low],[high]],[0.,height,0.]);S=network['S']
    error=np.max(abs(S-np.array([[r,t],[t,r]])))
    if error>1e-8:raise ValueError('Complex tunnelling coefficient mismatch.')
    return dict(native_dispersion_analytic_per_um=discrete,native_evanescent=values,barrier_T=abs(t)**2,barrier_R=abs(r)**2,
                barrier_max_complex_error=float(error),normal_continuity_max=float(network['interface_residuals'].max()))


def run(raw,complex_pairs=False,stored=False):
    result={'controls':controls(),'meshes':{}};raw.mkdir(parents=True,exist_ok=True)
    for r in (24,32):
        params=dict(span_um=[3.,3.],grid=[3*r,3*r],pml_um=0.,wavelength_um=1.55,
                    background_index=[CLAD,0.],mode_count=64,guess_index=CORE+.02,allow_reactive=True)
        for k in ((48,64) if complex_pairs else (32,48,64)):
            bases=[];failure=None
            for w in (.5,.46):
                key=f'r{r}-w{w}-m{k}'
                shape=dict(size_um=[w,.22],index=[CORE,0.]);settings=params|dict(mode_count=k,closed_complex_pairs=complex_pairs)
                try:
                    if stored and (raw/key/'receipt.json').exists():
                        rec=json.loads((raw/key/'receipt.json').read_bytes())
                        saved=rec['inputs']
                        if (saved['section']!=shape or {'closed_complex_pairs':False}|saved['params']!=settings or
                                hashlib.sha256((raw/key/'fields.npz').read_bytes()).hexdigest()!=rec['array_sha256']):
                            raise ValueError('Saved native input or archive identity differs.')
                    else:rec=acquire(raw,key,shape,settings)
                except ValueError as exc:
                    if 'Unresolved forward or reactive flux' not in str(exc) and 'near-cutoff auxiliary' not in str(exc):raise
                    failure=dict(width_um=w,reason=str(exc));break
                with np.load(raw/key/'fields.npz',allow_pickle=False) as a:
                    bases.append([dict(E=e,H=h,beta=b,n_eff=complex(*m['n_eff']),dA=1/r**2) for e,h,b,m in zip(a['E'],a['H'],a['beta'],rec['modes'])])
            if failure:
                result['meshes'][f'r{r}-m{k}']=dict(admitted=False,**failure)
                print(r,k,failure,flush=True);continue
            for projection in ('reciprocal','reciprocal-reverse'):
                net=vector_network(bases,[20.,20.],projection=projection);S=net['S'];channels=[0,1,2,k,k+1,k+2]
                total=np.array([port_power(bases[0],S[:k,i])+port_power(bases[1],S[k:,i]) for i in channels])
                result['meshes'][f'r{r}-m{k}-{projection}']=dict(auxiliary_evanescent=[int(sum(abs(m['beta'].real)<1e-7 for m in row)) for row in bases],
                    incident_channels=channels,continuity=net['interface_residuals'][0,channels].tolist(),power_closure=(total-1).tolist(),
                    same_mode_transmission=[float(abs(S[i+k if i<k else i-k,i])**2) for i in channels])
                row=result['meshes'][f'r{r}-m{k}-{projection}']
                if complex_pairs:
                    rng=np.random.default_rng(2604);scaled=[];pair_counts=[]
                    for group in bases:
                        amended=[];complex_count=0
                        for m in group:
                            if m['beta'].imag>1e-6:
                                scale=np.exp(rng.uniform(-1.,1.)+1j*rng.uniform(-np.pi,np.pi))
                                amended.append(dict(m,E=m['E']*scale,H=m['H']*scale))
                                complex_count+=int(abs(m['beta'].real)>1e-6)
                            else:amended.append(m)
                        scaled.append(amended);pair_counts.append(complex_count)
                    control=vector_network(scaled,[20.,20.],projection=projection)
                    row['complex_auxiliary_counts']=pair_counts
                    row['propagating_S_scale_error']=float(np.max(abs(control['S'][np.ix_(channels,channels)]-S[np.ix_(channels,channels)])))
                    # Compare physical discontinuity fields in one fixed normalization. The pooled
                    # E/H norms of an arbitrarily rescaled auxiliary basis are not physical units.
                    differences=[]
                    for ch in channels:
                        jumps=[]
                        for bset,nset in [(bases,net),(scaled,control)]:
                            fields=[section_field(group,nset['forward_left'][i,:,ch],nset['backward_right'][i,:,ch],20. if i==0 else 0.,20.)
                                    for i,group in enumerate(bset)]
                            jumps.append(np.concatenate([(fields[0][j][1:]-fields[1][j][1:]).ravel() for j in (0,1)]))
                        incident=bases[0 if ch<k else 1][ch%k]
                        norm=np.sqrt(np.sum(abs(incident['E'][1:])**2)+np.sum(abs(incident['H'][1:])**2))
                        differences.append(float(np.linalg.norm(jumps[1]-jumps[0])/norm))
                    row['physical_residual_scale_error']=max(differences)
                print(r,k,projection,net['interface_residuals'][0,channels],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('output',type=Path);p.add_argument('--complex-pairs',action='store_true');p.add_argument('--use-stored',action='store_true');a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=run(a.raw,a.complex_pairs,a.use_stored)
    a.output.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n')

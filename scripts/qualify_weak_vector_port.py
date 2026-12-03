"""Compare the weak terminal mode across windows, retaining unmatched radiation candidates."""
import argparse,json,os
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from measure_open_vector_modes import acquire,CORE,CLAD


def aperture(E,span):
    ny,nz=E.shape[1:];y=(np.arange(ny)/ny-.5)*span;z=(np.arange(nz)/nz-.5)*span
    yy,zz=np.meshgrid(np.arange(-24,25)/24,np.arange(-14,15)/24,indexing='ij')
    pts=np.stack([yy,zz],axis=-1)
    cut=[]
    for a,dy,dz in [(0,0,0),(1,span/ny/2,0),(2,0,span/nz/2)]:
        cut.append(RegularGridInterpolator((y+dy,z+dz),E[a],bounds_error=True)(pts))
    c=np.stack(cut);return c/np.linalg.norm(c)


def run(raw,historical):
    raw.mkdir(exist_ok=True,parents=True);out=[]
    for width,shift in ((.5,1.51),(.46,1.465)):
        with np.load(historical/f'step-r24-w{50 if width==.5 else 46:03}'/'fields.npz',allow_pickle=False) as base:
            ref=aperture(base['E'][2],3.)
        for span in (3.,4.5,6.):
            for layer in (0.,.5):
                n=round(24*span);reason=None
                for k in (4,1):
                    key=f'w{width}-s{span}-p{layer}-m{k}';params=dict(span_um=[span,span],grid=[n,n],wavelength_um=1.55,
                           background_index=[CLAD,0.],pml_um=layer,guess_index=shift,mode_count=k)
                    try:record=acquire(raw,key,dict(size_um=[width,.22],index=[CORE,0.]),params)
                    except (ValueError,RuntimeError) as exc:
                        reason=str(exc)
                        if k==1:out.append(dict(width_um=width,span_um=span,pml_um=layer,admitted=False,reason=reason))
                        continue
                    with np.load(raw/key/'fields.npz',allow_pickle=False) as archive:
                        candidates=[]
                        for E,m in zip(archive['E'],record['modes']):
                            field=aperture(E,span);overlap=float(abs(np.vdot(ref,field)))
                            parity=float(np.real(np.vdot(field[1],field[1,::-1]))/np.vdot(field[1],field[1]).real)
                            intensity=np.sum(abs(E)**2,axis=0);axis=(np.arange(n)/n-.5)*span
                            central=(abs(axis[:,None])<=1)&(abs(axis[None,:])<=.6)
                            candidates.append(dict(n_eff=m['n_eff'],overlap=overlap,central_fraction=float(intensity[central].sum()/intensity.sum()),
                                                  Ey_y_parity=parity,pml_fraction=m['pml_fraction'],Ez_fraction=m['Ez_fraction']))
                    candidates.sort(key=lambda q:-q['overlap']);first=candidates[0];second=candidates[1]['overlap'] if len(candidates)>1 else None
                    out.append(dict(width_um=width,span_um=span,pml_um=layer,admitted=True,count=k,multimode_failure=reason,candidates=candidates,
                                    resolved_overlap=first['overlap']>=.7 and second is not None and first['overlap']-second>=.05,
                                    above_light_line=bool(first['n_eff'][0]>CLAD)))
                    print(width,span,layer,first['n_eff'],first['overlap'],first['pml_fraction'],flush=True);break
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('historical',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});a.output.write_text(json.dumps(run(a.raw,a.historical),separators=(',',':'),allow_nan=False)+'\n')

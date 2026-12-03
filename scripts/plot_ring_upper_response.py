"""Render geometry, measured upper returns, intervention uncertainty and optical holdouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.ring_upper_response import configuration,material


def cplx(x):
    a=np.asarray(x);return a[...,0]+1j*a[...,1]


def render(receipt,out,manifest=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from PIL import Image
    r=json.loads(receipt.read_bytes());obs=r['observations'];wav=np.array([row['wavelength_nm'] for row in obs])
    fig=plt.figure(figsize=(13.6,7.1),layout='constrained');grid=fig.add_gridspec(2,3,width_ratios=[1.02,1,1])
    geo=fig.add_subplot(grid[:,0]);ax=[fig.add_subplot(grid[j,i]) for j in (0,1) for i in (1,2)]
    passed=sum(row['comparison']['qualified'] for row in obs)
    fig.suptitle(f'Upper-ring projected response · {passed}/{len(obs)} wavelengths qualify',x=.03,ha='left',fontsize=18,weight='semibold')
    measured=[]
    for role in ('dual-right','bare-left','bare-notch-left'):
        g=configuration(role)['geometry'];inv=material(g,'coupler')
        if r['new_native_ids'][role]['material_sha256']!=hashlib.sha256(np.ascontiguousarray(inv).tobytes()).hexdigest():
            raise ValueError('Figure geometry differs from the physical acquisition.')
        measured.append(1/inv[8,:,:,g['shape'][2]//2].astype(float));del inv
    reference,bare,cut=measured
    mask=np.zeros(bare.shape,np.uint8)
    mask[reference>1.05]=1;mask[(reference-bare)>.05]=2;mask[(bare-cut)>.05]=3
    h=1/g['resolution'];origin=g['origin_um']
    geo.imshow(mask.T,origin='lower',interpolation='nearest',extent=(origin[0]-.5*h,origin[0]+(mask.shape[0]-.5)*h,
        origin[1]-.5*h,origin[1]+(mask.shape[1]-.5)*h),cmap=ListedColormap(['#FCFCF7','#27484F','#DA8843','#C05A82']),vmin=0,vmax=3)
    geo.axhline(0,ls=':',color='#688482',lw=.9)
    for xx,label in [(-3.1,'West'),(3.1,'East')]:
        geo.plot([xx-.4,xx+.4],[0,0],lw=3,color='#0C838D')
        geo.annotate('',xy=(xx,.90),xytext=(xx,.08),arrowprops=dict(arrowstyle='-|>',color='#0C838D',lw=1.2))
        geo.text(xx,1.02,label,ha='center',fontsize=8.5,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1.5))
    geo.text(0,4.08,'Upper bus removed in bare cases',ha='center',fontsize=8,color='#93460C')
    geo.annotate('Lower notch in\nheld-out cases',xy=(2.2,-2.22),xytext=(-.3,-1.35),fontsize=8,color='#8D3C60',ha='center',
                 arrowprops=dict(arrowstyle='->',color='#8D3C60',lw=1))
    geo.text(0,-4.28,'Lower bus driven from each end',ha='center',fontsize=8)
    geo.set(title='Measured tangent planes',xlim=(-5.2,5.2),ylim=(-4.8,4.8),xlabel='x (µm)',ylabel='y (µm)')
    colors={'dual':'#B25721','bare':'#127A8B','east':'#186F94','west':'#AC532E'}
    for i,side in enumerate(('east','west')):
        for name,label in [('dual','Upper bus present'),('bare','Upper bus absent')]:
            vals=[abs(cplx(o['families'][name]['U'])[i,i]) if 'U' in o['families'][name] else np.nan for o in obs]
            ax[i].plot(wav,vals,color=colors[name],label=label,lw=1.4,marker='o',ms=3)
        ax[i].set(title=f'Projected return to {side} tangent',ylabel='Return amplitude magnitude')
        delta=np.array([abs(cplx(o['comparison']['delta_U'])[i,i]) if 'delta_U' in o['comparison'] else np.nan for o in obs])
        ok=np.array([o['comparison'].get('by_side',{}).get(side,{}).get('bus_effect_resolved',False) for o in obs],bool)
        ax[2].plot(wav,delta,color=colors[side],lw=1.2,label=side.capitalize())
        ax[2].plot(wav[ok],delta[ok],'o',mfc=colors[side],color=colors[side],ms=5)
        ax[2].plot(wav[~ok],delta[~ok],'o',mfc='white',color=colors[side],ms=5)
    floor=[o['comparison'].get('three_times_floor',np.nan) for o in obs]
    ax[2].plot(wav,floor,'--',color='#707C76',label='3 × empirical error',lw=1)
    ax[2].set(title='Projected change from adding the bus',ylabel='Magnitude of return change')
    for name,label in [('dual','Upper bus present'),('bare','Upper bus absent')]:
        err=[o['families'][name].get('empirical_amplitude_bounds',{}).get('max_heldout_error',np.nan) for o in obs]
        ax[3].plot(wav,err,color=colors[name],label=label,lw=1.3,marker='o',ms=3)
    ax[3].axhline(.05,color='#707C76',ls=':',lw=1,label='Prediction limit')
    ax[3].set(title='Projected notch-drive prediction',ylabel='Complex output error / incident norm')
    for axs in ax:
        axs.set_xlabel('Vacuum wavelength (nm)');axs.legend(frameon=False,fontsize=7.5);axs.grid(axis='y',alpha=.16)
        axs.spines[['top','right']].set_visible(False);axs.set_ylim(bottom=0)
        axs.title.set_fontsize(11)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=165,metadata={'Title':'IsoPhotonIX measured upper-half response and intervention'});plt.close(fig)
    with Image.open(out) as im:im.verify()
    with Image.open(out) as im:dims=list(im.size)
    if manifest:
        result=dict(input_sha256=digest(receipt),source_sha256=digest(__file__),sha256=digest(out),bytes=out.stat().st_size,
            dimensions=dims,matplotlib=matplotlib.__version__,local_path=str(out.resolve().relative_to(ROOT)),
            scope='Geometry derives from native tensor differences. Open bus-change markers did not meet all registered physical and uncertainty criteria. Reference-state amplitudes are measured on the two common curved ports.')
        manifest.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path)
    a=p.parse_args();render(a.receipt,a.output,a.manifest)

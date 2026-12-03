"""Plot the unshifted commercial/device spectra, registration sensitivity and measured cavity Q."""

import argparse
import json
from pathlib import Path
import numpy as np

from scripts.plot_registered_calibration import ROOT,digest,heading,record
from scripts.loaded_ring_x_registration import key

COLORS={20:'#15758F',24:'#9C5436'}
ROLES=('minus-half','zero','plus-half')
OFFSETS=(-.5,0.,.5)


def official_spectrum(path):
    from scripts.phase_component_comparison import ANSYS_SHA
    if digest(path)!=ANSYS_SHA:raise ValueError('Unrecognized original Ansys S attachment.')
    lines=path.read_text().splitlines();header='("port2","TE",1,"port1",1,"transmission")'
    i=next(j for j,line in enumerate(lines) if line.replace(' ','')==header)
    count=int(lines[i+1].strip('()').split(',')[0]);freq,amp,_=np.loadtxt(lines[i+2:i+2+count]).T
    order=np.argsort(1/freq)
    return (299792458e9/freq)[order],(amp**2)[order]


def render(public,output,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    ring,rp=record('loaded-ring-x-registration');poles,pp=record('loaded-ring-poles')
    portable=ring['portable_spectra'];source=ROOT/portable['cache_path']
    if digest(source)!=portable['sha256']:raise ValueError('Registered native spectrum hash mismatch.')
    commercial=public/'ansys-four-port.txt';vw,vp=official_spectrum(commercial)
    with np.load(source,allow_pickle=False) as arr:
        waves=arr['wavelength_um']*1000;meshes=arr['meshes'].tolist();positions=arr['position'].tolist()
        c=arr['channel'].tolist().index('drop')
        power=abs(arr['common_planes_and_center_s'][:,:,-1,:,c])**2
        mask=arr['power_valid'][:,:,:,c]
        fixed_power=abs(arr['commercial_fixed_mode_s'][:,:,-1,:,c])**2
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':9,'axes.labelcolor':'#23383C',
        'text.color':'#193238','axes.edgecolor':'#98AAAD','axes.linewidth':.75,'figure.facecolor':'white'})
    fig,axs=plt.subplots(2,2,figsize=(11.8,7.7),layout='constrained')
    fig.suptitle('Bus-loaded silicon ring with two 100 nm gaps',x=.053,ha='left',fontsize=20,fontweight='semibold')
    a,b,cax,d=axs.ravel();heading(a,'Unshifted central drop resonance');heading(b,'Peak height as the ring moves across the grid')
    heading(cax,'One-cell translation at fixed port planes');heading(d,'Loaded Q from linewidth and free decay')
    commercial_peak=poles['commercial_native']
    a.plot(vw,vp*100,color='#48515C',ls=':',marker='.',markersize=2.3,lw=1.1,label='Ansys FDTD samples')
    b.axhline(100*commercial_peak['peak_power'],color='#48515C',ls=':',lw=1.25,label='Published peak')
    any_decay_candidate=False
    for i,mesh in enumerate(meshes):
        col=COLORS[mesh];j=positions.index('zero');y=100*fixed_power[i,j]
        compare=ring['cases'][key(mesh,'zero')]['commercial_fixed_profile_check']['channels']['drop']
        fixed_ok=np.zeros(len(waves),dtype=bool)
        for start,end in compare['power_qualified_ranges']:fixed_ok[start:end+1]=True
        a.plot(waves,np.where(fixed_ok,y,np.nan),color=col,lw=1.6,label=f'FDTDX {mesh} cells/µm')
        a.plot(waves,np.where(~fixed_ok,y,np.nan),color=col,lw=.9,ls=':')
        entries=[ring['cases'][key(mesh,role)]['native_peaks'][1] for role in ROLES]
        y=100*np.array([v['drop_power'] for v in entries])
        low=100*np.array([min(v['window_peak_power']) for v in entries]);high=100*np.array([max(v['window_peak_power']) for v in entries])
        x=np.asarray(OFFSETS)+(-.014 if mesh==20 else .014)
        b.errorbar(x,y,yerr=np.stack((np.maximum(0,y-low),np.maximum(0,high-y))),color=col,lw=1.4,
                   capsize=3,label=f'{mesh} cells/µm')
        for xx,yy,entry in zip(x,y,entries):
            b.plot(xx,yy,'o',ms=5,mfc=col if entry['qualified'] else 'white',mec=col)
        ia,ib=[positions.index(k) for k in ('plus-half','minus-half')]
        delta=100*(power[i,ia]-power[i,ib])
        valid=mask[i,ia]&mask[i,ib]
        cax.plot(waves,np.where(valid,delta,np.nan),color=col,lw=1.35,label=f'+½ minus −½ · {mesh}')
        # These select three preregistered subcell positions within each mesh group.
        for k,role in enumerate(ROLES):
            q=poles['cases'][key(mesh,role)]
            xpos=k*2.75+i*.8
            measured=q['window_DFT_half_max'][-1]
            if measured['q'] is not None:
                d.plot(xpos,measured['q'],marker='o',ms=6,ls='none',mec=col,
                       mfc=col if q['standalone_FWHM_qualified'] else 'white')
            for pole in q['central_candidates']:
                any_decay_candidate=True
                d.plot(xpos+.14,pole['q'],marker='D',ms=4.7,ls='none',mec=col,
                       mfc=col if q['loaded_Q_optical_time_and_frequency_qualified'] else 'white')
    a.set(xlim=(1541,1554),xlabel='Vacuum wavelength (nm)',ylabel='Drop power (%)')
    a.legend(frameon=False,fontsize=8)
    b.set_xticks(OFFSETS,['−½','0','+½']);b.set(xlim=(-.65,.65),xlabel='Physical ring displacement (local mesh cells)',ylabel='Maximum drop power (%)')
    b.legend(frameon=False,fontsize=8)
    cax.axhline(0,color='#778689',lw=.65);cax.axhline(1,color='#778689',lw=.7,ls=':');cax.axhline(-1,color='#778689',lw=.7,ls=':')
    cax.legend(frameon=False,fontsize=8);cax.set(xlim=(1535,1562),xlabel='Vacuum wavelength (nm)',ylabel='One-cell translation Δdrop (percentage points)')
    d.axhline(commercial_peak['q'],color='#48515C',ls=':',lw=1.1)
    d.set_xticks([.4,3.15,5.9],['−½ cell','0','+½ cell']);d.set(ylabel='Loaded quality factor Q',xlabel='Registered physical translation')
    count=sum(poles['cases'][key(m,r)]['loaded_Q_optical_time_and_frequency_qualified'] for m in meshes for r in ROLES)
    d.text(.02,.035,f'{count}/6 linewidth and free-decay checks agree',transform=d.transAxes,fontsize=8,color='#35484B')
    handles=[Line2D([],[],marker='o',ls='none',color='#35484B',label='Linewidth'),
             Line2D([],[],ls=':',color='#48515C',label='Ansys sampled linewidth')]
    if any_decay_candidate:
        handles.append(Line2D([],[],marker='D',ls='none',color='#35484B',label='Multi-probe decay candidate'))
    d.legend(handles=handles,frameon=False,fontsize=8,loc='best')
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=175,metadata={'Title':'IsoPhotonIX / loaded ring registration and Q'});plt.close(fig)
    with Image.open(output) as im:
        im.verify()
    with Image.open(output) as im:
        if im.size!=(2065,1347):raise ValueError('Unexpected output dimensions.')
    m={'schema':1,'inputs_sha256':{str(q.relative_to(ROOT)):digest(q) for q in (rp,pp,commercial,source)},
       'source_sha256':{str(q.relative_to(ROOT)):digest(q) for q in (Path(__file__).resolve(),ROOT/'scripts/plot_registered_calibration.py')},
       'local_file':str(output.resolve().relative_to(ROOT)),'bytes':output.stat().st_size,'sha256':digest(output),
       'dimensions':[2065,1347],'matplotlib':matplotlib.__version__,
       'scope':'The spectral overlay uses the matched fixed central modal profile at the vendor planes; the peak-registration and cavity analyses retain the wavelength-dependent local profiles. All local and commercial spectra retain their measured wavelengths. Open linewidth markers indicate incomplete qualification; diamond marks require a candidate meeting the native multi-probe temporal controls.'}
    if manifest:manifest.write_text(json.dumps(m,indent=2)+'\n')


def power_figure(output,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    ring,rp=record('loaded-ring-x-registration')
    sample=ring['cases'][key(20,'zero')]['commercial_fixed_profile_check']['central_peak_power_budget']['same_frequency_at_public_sampled_peak']
    rows=[('Ansys FDTD',sample['wavelength_um']*1000,sample['public'],True)]
    for mesh in (20,24):
        for pos,tag in zip(ROLES,('−½','0','+½')):
            b=ring['cases'][key(mesh,pos)]['commercial_fixed_profile_check']['central_peak_power_budget']
            x=b['same_frequency_at_native_sampled_peak']
            rows.append((f'{mesh} cells/µm   {tag} cell',x['wavelength_um']*1000,x['native'],b['matched_power_accounting_qualified']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#A3ADAF'})
    fig,ax=plt.subplots(figsize=(10.3,5.9),layout='constrained')
    fig.suptitle('Where incident power goes at the drop peak',x=.03,ha='left',fontsize=19,fontweight='semibold',color='#193238')
    top=len(rows)-1;offset=np.zeros(len(rows))
    colors={'drop':'#17798A','through':'#92C0BD','reflection':'#BD5A3D','add_side':'#E59B72','uncollected':'#CED2D6'}
    labels={'drop':'Drop','through':'Through','reflection':'Return to input','add_side':'Upper add port','uncollected':'Uncollected'}
    y=np.arange(top,-1,-1)
    for field,color in colors.items():
        values=100*np.array([r[2][field] for r in rows])
        ax.barh(y,values,height=.68,left=np.where(values>=0,offset,0),color=color,edgecolor='white',linewidth=.65,label=labels[field])
        if field=='drop':
            for yy,v in zip(y,values):ax.text(v*.5,yy,f'{v:.1f}%',color='white',weight='bold',ha='center',va='center',fontsize=9)
        offset+=np.maximum(0,values)
    ax.axvline(100,color='#41525B',lw=.7)
    ax.set_xlim(min(0,100*min(r[2]['uncollected'] for r in rows))-.5,max(100,offset.max())+1)
    ax.set_yticks(y,[f'{name} · {nm:.2f} nm'+('' if passed else ' *') for name,nm,_,passed in rows])
    ax.set_xlabel('Percent of lower-left incident guided power')
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.48,-.14))
    if any(not r[3] for r in rows):ax.text(.005,-.28,'* One or more local power controls failed.',transform=ax.transAxes,color='#8C4632')
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=175,metadata={'Title':'IsoPhotonIX loaded-ring four-port power budget'});plt.close(fig)
    with Image.open(output) as im:
        im.verify()
    with Image.open(output) as im:size=im.size
    if size!=(1802,1032):raise ValueError('Unexpected power figure size.')
    if manifest:
        m={'input_sha256':{str(rp.relative_to(ROOT)):digest(rp)},'script_sha256':digest(Path(__file__)),
           'bytes':output.stat().st_size,'sha256':digest(output),'dimensions':list(size),'matplotlib':matplotlib.__version__,
           'local_file':str(output.resolve().relative_to(ROOT)),'scope':'Each row uses its own sampled central drop maximum. All four TE guided powers are measured with the central port profile; uncollected is the signed complement to their sum.'}
        manifest.write_text(json.dumps(m,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--public',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path)
    p.add_argument('--budget-output',type=Path);p.add_argument('--budget-manifest',type=Path)
    a=p.parse_args();render(a.public.resolve(),a.output.resolve(),a.manifest)
    if a.budget_output:power_figure(a.budget_output.resolve(),a.budget_manifest)

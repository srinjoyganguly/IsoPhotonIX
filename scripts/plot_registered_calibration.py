"""Plot native calibration measurements and preserve their source and rendering identity."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
if __package__:
    from .check_benchmark_manifest import calibration_bytes
else:
    from check_benchmark_manifest import calibration_bytes


ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/verification'
PALETTE={'T':'#14799A','R':'#B35335','up':'#238068','down':'#704B93'}
LABELS={'T':'Guided through','R':'Guided return','up':'Upward','down':'Downward'}


def digest(path):
    return hashlib.sha256(calibration_bytes(path)).hexdigest()


def record(name):
    path=EVIDENCE/(name+'.json')
    return json.loads(calibration_bytes(path)),path


def heading(ax,title):
    ax.set_title(title,loc='left',fontweight='semibold',fontsize=12,pad=10)
    ax.grid(axis='y',color='#CBD5D6',alpha=.55,linewidth=.65)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='both',colors='#35484B',labelsize=9)


def grating(plt):
    fd,fp=record('grating-xz-sampling');me,mp=record('grating-xz-meep')
    if me['cuda_receipt_sha256']!=digest(fp):raise ValueError('Independent comparison used a different FDTDX acquisition.')
    wave=np.asarray(fd['wavelength_um'])*1000
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.7),layout='constrained')
    fig.suptitle('Eight-period silicon grating',x=.052,ha='left',fontweight='semibold',fontsize=21)
    a,b,c,d=axes.flatten()
    heading(a,'Measured directional power')
    native=fd['cases']['native']['final']
    for name,color in PALETTE.items():
        a.plot(wave,100*np.array(native[name]),'-',color=color,label=LABELS[name],lw=1.6)
        for mesh,marker in [('40','s'),('60','o')]:
            vals=me['cases'][mesh]
            a.plot(wave,100*np.where(vals['valid'],vals['values'][name],np.nan),ls='none',marker=marker,
                   ms=5 if mesh=='40' else 3,mfc='none' if mesh=='40' else color,mec=color,mew=.85)
    a.set_ylabel('Fraction of incident power (%)')
    a.legend(ncol=2,frameon=False,fontsize=8,loc='upper right')
    a.text(.01,.025,'Line: FDTDX 40     □ Meep 40     ● Meep 60 cells/µm',transform=a.transAxes,fontsize=8,color='#35484B')
    a.set_ylim(-3,max(66,105*max(max(native[k]) for k in PALETTE)))
    heading(b,'Power difference at the finer Meep mesh')
    diff=me['comparisons']['FDTDX40_minus_Meep60']
    for k,color in PALETTE.items():
        delta=100*np.asarray(diff[k]['signed_difference']);valid=diff[k]['joint_valid']
        b.plot(wave,np.where(valid,delta,np.nan),color=color,lw=1.25,marker='o',ms=3.7,label=LABELS[k])
    b.axhline(0,color='#687579',lw=.7)
    b.set_ylabel('FDTDX 40 − Meep 60 (percentage points)')
    b.legend(ncol=2,frameon=False,fontsize=8)
    b.text(.02,.025,'Acceptance limit ±3 percentage points',transform=b.transAxes,fontsize=8,color='#35484B')
    ylim=max(.4,1.35*max(np.max(abs(np.array(diff[k]['signed_difference'])))*100 for k in PALETTE))
    b.set_ylim(-ylim,ylim)
    heading(c,'Effect of 25 → 50 nm material averaging')
    markers=(('x_effect','Groove direction','#6685AB'),('z_effect','Etch direction','#D27B47'))
    for field,label,color in markers:
        y=np.asarray(fd['factorial']['interior_t'][field])
        c.plot(wave,y,color=color,lw=1.6,marker='o',ms=4,label=label)
    c.axhline(0,color='#687579',lw=.7)
    c.legend(frameon=False,fontsize=8)
    c.set_ylabel('Through phase change at tooth boundaries (rad)')
    heading(d,'Cross-solver phase at the physical ports')
    d.axhspan(-.1,.1,color='#DCECE5',zorder=0)
    for qty,color,channel in [('t',PALETTE['T'],'Through'),('r',PALETTE['R'],'Return')]:
        for mesh,ls in [(40,'--'),(60,'-')]:
            v=me['comparisons'][f'FDTDX40_minus_Meep{mesh}'][qty]
            change=np.asarray(v['signed_difference'])
            mask=np.asarray(v['joint_valid'])
            d.plot(wave,np.where(mask,change,np.nan),ls=ls,color=color,marker='o',ms=3.2,lw=1.4,label=f'{channel} · Meep {mesh}')
            failed=mask & ~np.asarray(v['passes'])
            if failed.any():d.scatter(wave[failed],change[failed],s=68,facecolors='none',edgecolors='#A72F34',linewidths=1.2,zorder=4)
    d.axhline(.1,color='#398366',lw=.9);d.axhline(-.1,color='#398366',lw=.9)
    d.legend(frameon=False,ncol=2,fontsize=8,loc='lower center')
    d.set_ylabel('FDTDX − Meep phase (rad)');d.set_ylim(-.124,.136)
    for ax in axes.flat:
        ax.set_xticks(wave);ax.set_xlabel('Vacuum wavelength (nm)');ax.set_xlim(1495,1605)
    return fig,[fp,mp]


def save(study,output,manifest=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    output=output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':9,'axes.labelcolor':'#23383C',
                        'text.color':'#193238','axes.edgecolor':'#98AAAD','axes.linewidth':.75,'figure.facecolor':'white'})
    if study=='grating':fig,inputs=grating(plt)
    else:raise ValueError('Unsupported study.')
    metadata={'Title':'IsoPhotonIX measured calibration / '+study,'Software':'Matplotlib '+matplotlib.__version__}
    fig.savefig(output,dpi=175,metadata=metadata);plt.close(fig)
    with Image.open(output) as im:
        if im.format!='PNG' or im.size[0]<1500 or im.size[1]<900:raise ValueError('Scientific figure dimensions failed.')
        im.verify()
    with Image.open(output) as im:
        a=np.array(im.convert('RGB'))
        if not .01<np.mean(a.min(axis=2)<220)<.50:raise ValueError('Unexpected rendered figure coverage.')
        width,height=im.size
    if manifest:
        r={'schema':1,'study':study,'source_SHA256':{str(p.relative_to(ROOT)):digest(p) for p in inputs},
           'plotter_sha256':digest(Path(__file__)),'local_file':str(output.relative_to(ROOT)),'file_sha256':digest(output),
           'pixel_dimensions':[width,height],'bytes':output.stat().st_size,'matplotlib':matplotlib.__version__,
           'reproduce':f'PYTHONPATH=. .local/meep-conda/bin/python scripts/plot_registered_calibration.py {study} --output {output.relative_to(ROOT)}',
           'scope':'Drawn from the measured local and independent solver receipts. All comparisons retain their registered masks and signed conventions.'}
        manifest.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',choices=('grating',))
    p.add_argument('--output',required=True,type=Path);p.add_argument('--manifest',type=Path)
    a=p.parse_args();save(a.study,a.output,a.manifest)

"""Plot complementary-bend transfer, phase convergence and conditional resonance sensitivity."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.plot_registered_calibration import ROOT,digest,heading,record

COLORS={'lumerical':'#176A79','tidy3d':'#AE552E'}
LABELS={'lumerical':'Ansys stack · R = 3.1 µm','tidy3d':'Tidy3D stack · R = 5.0 µm'}


def unpack_ranges(ranges,n):
    mask=np.zeros(n,dtype=bool)
    for lo,hi in ranges:mask[lo:hi+1]=True
    return mask


def draw(output,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    receipt,meta=record('differential-bend');cache=receipt['portable_spectra']
    source=ROOT/cache['cache_path']
    if digest(source)!=cache['sha256']:raise ValueError("Differential-bend source does not match the receipt.")
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':9,'axes.labelcolor':'#23383C',
        'text.color':'#193238','axes.edgecolor':'#98AAAD','axes.linewidth':.75,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.7),layout='constrained')
    fig.suptitle('Complementary silicon bends on two Cartesian meshes',x=.052,ha='left',fontsize=20,fontweight='semibold')
    a,b,c,d=axes.ravel()
    heading(a,'Guided through power on the finer mesh');heading(b,'Mesh change in differential half-circle phase')
    heading(c,'Where the 1550 nm phase change comes from');heading(d,'Conditional shift for two identical half circles')
    with np.load(source,allow_pickle=False) as raw:
        waves=raw['wavelength_um']*1000
        for i,vendor in enumerate(raw['vendor'].tolist()):
            color=COLORS[vendor];label=LABELS[vendor];r=receipt['mesh_comparisons'][vendor]
            for j,(angle,line) in enumerate([(90,'-'),(270,'--')]):
                transfer=raw['transmission_at_tangencies'][i,1,0,j]
                good=raw['transmission_valid'][i,1,0,j]
                a.plot(waves,np.where(good,100*abs(transfer)**2,np.nan),color=color,ls=line,lw=1.3,label=f'{angle}° · {label.split(" · ")[0]}')
            q=raw['ratio_270_over_90'][i,:,0]
            shift=np.angle(q[1]*np.conj(q[0]))
            usable=unpack_ranges(r['joint_local_pass_ranges'],len(waves))
            b.plot(waves,np.where(usable,shift,np.nan),color=color,lw=1.6,label=label)
            b.plot(waves,np.where(~usable,shift,np.nan),color=color,ls=':',alpha=.55,lw=1)
            central=next(item for item in r['center_observations'] if item['wavelength_um']==1.55)
            w=np.flatnonzero(waves==1550.).item()
            if abs(shift[w]-central['wrapped_mesh_delta_rad'])>1e-10:raise ValueError('Central phase discrepancy.')
            parts=np.array([central[n] for n in ('straight_half_arc_mesh_prediction_rad',
                'measured_phase_mesh_delta_beyond_straight_rad','wrapped_mesh_delta_rad')])
            if abs(parts[0]+parts[1]-parts[2])>1e-10:raise ValueError('The phase partition does not close.')
            centers=np.arange(3)+(i-.5)*.34
            c.bar(centers,parts,width=.30,color=color,alpha=.94,label=label.split(' · ')[0])
            for x,val in zip(centers,parts):c.text(x,val+(.025 if val>=0 else -.025),f'{val:+.2f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=8)
            measured=next(x for x in r['conditional_full_ring_sensitivity']['rows'] if x['wavelength_um']==1.55)
            for j,term in enumerate(('straight','curvature_excess','total')):
                pair=measured['signed_first_order_resonance_displacement_nm_ranges'][term]
                mid=np.mean(pair)
                d.errorbar(centers[j],mid,yerr=[[mid-pair[0]],[pair[1]-mid]],fmt='o',color=color,
                           ms=5.1,lw=1,elinewidth=1.5,capsize=3)
                d.annotate(f'{mid:+.2f}',(centers[j],mid),xytext=(0,6 if mid>=0 else -12),
                           textcoords='offset points',ha='center',fontsize=8)
    a.set(xlabel='Vacuum wavelength (nm)',ylabel='Guided through power (%)')
    a.legend(frameon=False,ncol=2,fontsize=8)
    b.axhspan(-.1,.1,color='#ECF2ED',zorder=-3);b.axhline(0,color='#A1ACAA',lw=.7)
    b.set(xlabel='Vacuum wavelength (nm)',ylabel='24 − 20 cells/µm (rad)')
    b.legend(frameon=False,fontsize=8)
    c.axhline(0,color='#8B9393',lw=.7);c.set_xticks(range(3),['Straight','Residual','Total']);c.set_ylabel('Half-circle phase difference (rad)')
    c.set_ylim(-.9,1.05);c.legend(frameon=False,fontsize=8,loc='lower right')
    d.axhspan(-1,1,color='#ECF2ED',zorder=-3);d.axhline(0,color='#A1ACAA',lw=.7)
    d.set_xticks(range(3),['Straight','Residual','Total']);d.set_ylabel('Equivalent resonance shift (nm)')
    lo,hi=d.get_ylim();d.set_ylim(lo-.75,hi+.75)
    for ax in (a,b):ax.set_xlim(waves[0],waves[-1])
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=175,metadata={'Title':'IsoPhotonIX / differential phase of complementary bends'});plt.close(fig)
    with Image.open(output) as im:im.verify()
    with Image.open(output) as im:
        if im.size!=(2065,1347):raise ValueError('Unexpected publication figure dimensions.')
    if manifest:
        manifest.write_text(json.dumps({'schema':1,'sources':{str(p.relative_to(ROOT)):digest(p) for p in (meta,source,Path(__file__).resolve(),ROOT/'scripts/plot_registered_calibration.py')},
          'local_path':str(output.resolve().relative_to(ROOT)),'sha256':digest(output),'bytes':output.stat().st_size,'dimensions':[2065,1347],
          'scope':'Native FDTDX field transfers on the physical Ansys/Tidy3D cross-sections; no commercial isolated through values were supplied. Dotted portions fail the local checks. Shaded limits are ±0.10 rad and ±1 nm. The shift is a conditional first-order fixed-order estimate without the bus; separate systematic envelopes need not add.'},indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',required=True,type=Path);a.add_argument('--manifest',type=Path)
    args=a.parse_args();draw(args.output,args.manifest)

"""Plot measured complex-poynting ring cross sections and directional consistency checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.loaded_ring_direction import SIDES,WAVELENGTHS
from scripts.loaded_ring_direction_analysis import DX,modes
from scripts.loaded_ring_x_registration import key,read
from scripts.plot_registered_calibration import ROOT,digest,heading

COLORS={'east':'#15758F','west':'#A25538'}


def render(data,baseline,receipt,out,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from PIL import Image
    public=json.loads(receipt.read_bytes());stage=data/'ring.npz'
    if digest(stage)!=public['acquisitions']['ring']['field']:raise ValueError('Measured ring fields have changed.')
    _,prior=read(baseline,key(20,'bottom-reference'))
    with np.load(prior,allow_pickle=False) as raw:inc=modes(raw,WAVELENGTHS)[-1,:,0,0]
    w=int(np.flatnonzero(WAVELENGTHS==1.545675).item())
    if public['observations'][w]['wavelength_nm']!=1000*WAVELENGTHS[w]:raise ValueError('Wavelength identity differs.')
    records=public['observations'][w]['sides']
    with np.load(stage,allow_pickle=False) as ar:
        if not np.array_equal(ar['surface_wavelength_um'],WAVELENGTHS):raise ValueError('Native wavelength set differs.')
        fields=ar['surface_EH_y'][-1,w,[1,4]]/inc[w]
        xx=ar['surface_x_um'][[1,4]];zz=ar['surface_z_um'][[1,4]]
    density=.5*np.real(fields[:,1]*fields[:,2].conj()-fields[:,0]*fields[:,3].conj())
    if not np.allclose(density.sum(axis=(1,2))*DX**2,[records[s]['direct_signed_flux_over_incident'] for s in SIDES],atol=1e-10,rtol=1e-10):
        raise ValueError('Map integral differs from readout receipt.')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':9,'axes.labelcolor':'#23383C',
        'text.color':'#193238','axes.edgecolor':'#98AAAD','axes.linewidth':.75,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.7),layout='constrained')
    fig.suptitle('Direction of power flow inside the loaded ring',x=.052,ha='left',fontsize=20,fontweight='semibold')
    vmax=float(np.max(abs(density)))
    for i,side in enumerate(SIDES):
        ax=axes[0,i];center=3.1 if side=='east' else -3.1
        heading(ax,side.capitalize()+' tangent at 1545.675 nm')
        obj=ax.pcolormesh(xx[i]-center,zz[i],density[i].T,cmap='RdBu_r',vmin=-vmax,vmax=vmax,shading='nearest',rasterized=True)
        ax.add_patch(Rectangle((-.2,-.09),.4,.18,ec='black',fc='none',lw=1.0))
        ax.set(aspect='equal',xlabel='Laboratory x offset from ring centerline (µm)',ylabel='Height z (µm)',xlim=(-.9,.9),ylim=(-.9,.9))
        ax.text(.04,.95,f"Net +y flux / incident = {records[side]['direct_signed_flux_over_incident']:+.3f}",transform=ax.transAxes,
                va='top',size=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=2))
    fig.colorbar(obj,ax=axes[0,:],shrink=.91,label='Signed +y power / incident power / µm²')
    a,b=axes[1];heading(a,'Opposite-direction share, curved references');heading(b,'Prediction at the held-out central plane')
    wave=np.array([r['wavelength_nm'] for r in public['observations']])
    for side in SIDES:
        rr=[r['sides'][side] for r in public['observations']]
        frac=np.array([np.nan if v['counter_fraction_bent'] is None else 100*v['counter_fraction_bent'] for v in rr])
        q=np.array([v['qualified'] for v in rr]);c=COLORS[side]
        a.plot(wave,frac,color=c,lw=1.1,label=side.capitalize());a.plot(wave[q],frac[q],'o',ms=5,color=c)
        a.plot(wave[~q],frac[~q],'o',ms=5,mfc='white',mec=c)
        b.plot(wave,[v['heldout_RMS_bent'] for v in rr],marker='o',ms=3,color=c,lw=1.2,label=side.capitalize())
    a.set(xlabel='Vacuum wavelength (nm)',ylabel='Counter share of both reference-state powers (%)')
    a.legend(frameon=False,fontsize=8,handles=[Line2D([],[],color=COLORS[s],label=s.capitalize()) for s in SIDES]+[
        Line2D([],[],color='#46565C',marker='o',ls='none',mfc='white',ms=5,label='Incomplete direction checks')])
    b.axhline(.15,color='#727E80',ls=':',lw=1.2,label='0.15 spatial error limit')
    b.set(xlabel='Vacuum wavelength (nm)',ylabel='Relative RMS error in complex electric and magnetic fields')
    b.legend(frameon=False,fontsize=8)
    out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=175,metadata={'Title':'IsoPhotonIX measured power-flow direction'});plt.close(fig)
    with Image.open(out) as im:im.verify()
    with Image.open(out) as im:
        if im.size!=(2065,1347):raise ValueError('Unexpected dimensions.')
    if manifest:
        meta=dict(inputs={str(p.resolve().relative_to(ROOT)):digest(p) for p in (stage,prior,receipt,Path(__file__),ROOT/'scripts/loaded_ring_direction_analysis.py')},
             local_path=str(out.resolve().relative_to(ROOT)),bytes=out.stat().st_size,sha256=digest(out),matplotlib=matplotlib.__version__,
             dimensions=[2065,1347],scope='Upper maps are directly measured signed flux. Lower directional shares come from two finite curved reference states. Open points fail one or more declared qualification gates, preserved in the numerical receipt.')
        manifest.write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ('data','baseline','receipt','output'):cli.add_argument('--'+field,required=True,type=Path)
    cli.add_argument('--manifest',type=Path);a=cli.parse_args()
    render(a.data,a.baseline,a.receipt,a.output,a.manifest)

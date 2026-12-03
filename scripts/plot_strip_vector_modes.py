"""Generate the public finite-strip figure solely from the immutable native fields and qualification receipts."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]


def make(state,out):
    fig=plt.figure(figsize=(9.9,3.55),layout='constrained')
    grid=fig.add_gridspec(1,3,width_ratios=[1,1,1.12])
    families=('quasi-TE','quasi-TM')
    for i,family in enumerate(families):
        job=json.loads((state/(family+'-r160.json')).read_text())['job']
        folder=state/'runs'/job;meta=json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'arrays.npz') as arrays:
            y,z=arrays['y_um'],arrays['z_um']
            field=np.sum(abs(arrays['electric'])**2,axis=0)
        ax=fig.add_subplot(grid[i])
        image=ax.pcolormesh(y,z,np.maximum(-35.,10*np.log10(np.maximum(field.T/field.max(),1e-12))),
                            cmap='magma',vmin=-35.,vmax=0.,shading='nearest',rasterized=True)
        ax.add_patch(Rectangle((-.25,-.11),.5,.22,fill=False,ec='white',lw=.85,ls='--'))
        ax.set(xlim=(-.78,.78),ylim=(-.71,.71),aspect='equal',xlabel='y (µm)',ylabel='z (µm)',
               title=f"{family}  ·  $n_{{eff}}$ {meta['metrics']['n_eff']:.4f}")
        ax.tick_params(labelsize=8)
        fig.colorbar(image,ax=ax,orientation='horizontal',shrink=.83,pad=.12,label='Normalized |E|² (dB)',ticks=[-35,-20,-10,0])
    ax=fig.add_subplot(grid[2])
    ax.axhspan(-1,1,color='#d8ecde',alpha=.8);ax.axhline(0,c='#909090',lw=.75)
    references=[.19145485,.35608204]
    for family,ref,color,marker in zip(families,references,['#007776','#a34915'],['o','s']):
        changes=[]
        for mesh in (32,48,64,96,128,160):
            job=json.loads((state/f'{family}-r{mesh}.json').read_text())['job']
            m=json.loads((state/'runs'/job/'metadata.json').read_text())
            changes.append(100*(m['metrics']['mode_area_um2']/ref-1))
        ax.plot([32,48,64,96,128,160],changes,c=color,marker=marker,ms=4,lw=1.5,label=family)
    ax.set(title='Mode area vs. published Tidy3D',xlabel='Resolution (cells/µm)',ylabel='Signed difference (%)',xticks=[32,64,96,128,160])
    ax.grid(axis='y',alpha=.20);ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower left',frameon=False,fontsize=8)
    ax.tick_params(labelsize=8)
    fig.savefig(out,dpi=145);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();make(a.state,a.output)

"""Plot the native 20/10 nm metric controls with their independent time- and frequency-domain measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(per,fdtdx,output):
    wave=1000*np.asarray(per['wavelength_um'])
    fig,axes=plt.subplots(2,1,figsize=(8.2,6.3),layout='constrained',sharex=True)
    a,b=axes
    gold=100*np.array(per['continuous']['25']['R_T'])[:,0]
    a.plot(wave,gold,label='Continuous interfaces · Fourier modal',c='#172a42',linewidth=2.3)
    held=[r['wavelength_nm'] for r in per['native_comparison']]
    meep=[100*r['native'][-1]['power'][0] for r in per['native_comparison']]
    a.plot(held,meep,'o',mfc='white',mec='#dc5b38',ms=8,mew=1.8,label='Meep · 100 cells/µm')
    metric=[100*next(reversed(v['measurements']['10'].values()))['signed_R_T'][-1][0] for v in fdtdx['wavelengths']]
    a.plot(held,metric,'+',color='#167c78',ms=11,mew=1.6,label='FDTDX · ≤10 nm at tooth')
    a.set_ylabel('Total reflected power (%)')
    a.legend(loc='upper right',fontsize=8,frameon=True)
    a.set_title('One infinite 620 nm grating period, TE plane wave at 14.5°',loc='left',fontsize=13,weight='bold')
    b.plot(wave,np.zeros_like(wave),color='#132b40',lw=1)
    for tag,color,label in [('volume-average','#a44b40','Volume interpolation'),('residual-depth-only','#655a9c','Film only'),
                            ('residual-and-tooth-depth','#187c76','Film and tooth')]:
        raw=100*np.array(per['vertical_screens']['12'][tag]['R_T'])[:,0]
        b.plot(wave,raw-gold,color=color,lw=1.7,label=label)
    b.set_title('Signed reflectance error with the 12 cells/µm vertical material profile',loc='left',fontsize=11,weight='bold')
    b.legend(loc='upper right',fontsize=8)
    b.set_xlabel('Vacuum wavelength (nm)')
    b.set_ylabel('Computed − continuous (pp)')
    for ax in axes:
        ax.grid(axis='y',color='#d8dce0',linewidth=.65);ax.spines[['right','top']].set_visible(False)
        ax.set_xlim(1497,1603)
    fig.savefig(output,dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--periodic',type=Path,required=True);p.add_argument('--metric',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plot(json.loads(a.periodic.read_bytes()),json.loads(a.metric.read_bytes()),a.output)

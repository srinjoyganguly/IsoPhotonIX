"""Render the registered comparison of angular wall harmonics and external ring power."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from backend.dataset_catalog import required_report_bytes
from scripts.plot_registered_calibration import ROOT,digest


def render(receipt,output,manifest=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    raw=required_report_bytes(receipt)
    if receipt.suffix=='.gz':
        raw=gzip.decompress(raw)
    study=json.loads(raw)
    rows=study['conclusions']['ratios']
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.9),sharey=True,layout='constrained')
    fig.suptitle('Does the sampled wall explain the return-power trend?',x=.05,ha='left',weight='semibold',fontsize=16)
    offsets=[-.18,0,.18];colors=['#133746','#007988','#AB522E'];markers=['D','o','s']
    labels=['Measured return + add power','Core-area harmonic squared','Reciprocal operator proxy squared']
    for ax,sigma in zip(axes,(.14,.28)):
        for ix,mesh in enumerate((20,24)):
            result=rows[f'r{mesh}-sigma{sigma}']
            vals=(result['measured_opposing_power_ratio'],result['squared_ratios']['scalar_abs'],result['squared_ratios']['operator_abs'])
            if min(vals)<=0 or not np.isfinite(vals).all():raise ValueError('Expected finite positive measured and derived ratios.')
            for j,v in enumerate(vals):
                ax.plot(ix+offsets[j],v,marker=markers[j],ms=6.5,ls='none',color=colors[j],label=labels[j] if ix==0 else None)
                ax.annotate(f'{v:.3g}',(ix+offsets[j],v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8,color=colors[j])
        ax.set_title(f'Trial radial width {sigma:.2f} µm',loc='left',fontsize=11)
        ax.set_xlim(-.44,1.44);ax.set_xticks([0,1],['20 cells/µm','24 cells/µm'])
        ax.set_yscale('log');ax.set_ylim(.018,310)
        ax.set_yticks([.03,.1,.3,1,3,10,30,100]);ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_yticklabels(['0.03','0.1','0.3','1','3','10','30','100'])
        ax.axhline(1,ls=':',color='#6D7E81',lw=1.)
        ax.grid(axis='y',alpha=.15);ax.spines[['right','top']].set_visible(False)
        ax.set_xlabel('Native Maxwell resolution')
    axes[0].set_ylabel('Half-cell / unshifted ratio')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=8.5)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=165,metadata={'Title':'IsoPhotonIX native ring wall harmonics and measured opposing power'});plt.close(fig)
    from PIL import Image
    with Image.open(output) as im:im.verify()
    with Image.open(output) as im:dims=list(im.size)
    if manifest:
        result=dict(input_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=digest(Path(__file__)),sha256=digest(output),bytes=output.stat().st_size,
            dimensions=dims,matplotlib=matplotlib.__version__,local_path=str(output.resolve().relative_to(ROOT)),
            scope='Measured four-port power ratios at each device central maximum. The two squared m=24 geometry proxies share only an ordering test, with no fitted absolute scale or electromagnetic power interpretation.')
        manifest.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,default=ROOT/'docs/verification/ring-wall-angular.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path)
    a=p.parse_args();render(a.receipt,a.output,a.manifest)

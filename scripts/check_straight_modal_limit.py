"""Test a first-order finite-grid diagnostic against an analytic slab and independent MPB.

Direct Tidy3D indices remain in the report even if extrapolation passes. Each intercept
comes from the equation n(m) = n_limit + A/m, where m is cells per micrometre.
The two vendor material treatments are never shifted or fitted to a vendor observable.
"""
import argparse
import json
import math
from pathlib import Path

from scripts.check_straight_registration_mpb import BASE,DIMENSIONS,FIXED,MATERIALS,PORT_WAVE,VENDORS,sha
from scripts.check_straight_registration_refinement import tidy_mode

# Evaluated with 128-cell numbers known, before any 160 or 192-cell local Tidy3D modes.
LIMIT=.002


def intercept(coarse,fine):
    a,b=coarse['mesh'],fine['mesh']
    if a<=0 or b<=a:raise ValueError('Two increasing positive mesh resolutions are required.')
    return (b*fine['neff']-a*coarse['neff'])/(b-a)


def modal_limit(rows):
    if len(rows)!=3 or [r['mesh'] for r in rows]!=[128,160,192]:
        raise ValueError('Registered 128/160/192 sequence is required.')
    settings=('vendor','wavelength_um','treatment','slab','span_um')
    if any(any(row[k]!=rows[0][k] for k in settings) for row in rows[1:]):
        raise ValueError('Cannot extrapolate unmatched geometries, wavelengths or materials.')
    if not all(math.isfinite(r['neff']) for r in rows):
        raise ValueError('Finite measured phase indices are required.')
    estimates=[intercept(a,b) for a,b in zip(rows,rows[1:])]
    residual=max(abs(a-b) for a,b in zip(estimates,estimates[1:]))
    return dict(pair_intercepts=estimates,intercept_160_192=estimates[-1],intercept_drift=residual,
                internal_limit_gate=all(r['mode_qualified'] for r in rows) and residual<=LIMIT)


def main():
    import tidy3d as td
    td.config.logging.level='ERROR'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    refs=json.loads(VENDORS.read_bytes())['references']
    tpath=BASE/'straight-registration-tidy-fine.json'; mpath=BASE/'straight-registration-mpb-fine.json'
    base=json.loads(tpath.read_bytes())
    independent=json.loads(mpath.read_bytes())
    # Validate the same interface-sampled method first in a physical limit with known solution.
    slab=[base['slabs'][-1]]
    for m in (160,192):slab.append(tidy_mode('tidy3d',m,2.5,1.55,FIXED,True,refs))
    control=modal_limit(slab)
    analytic=slab[-1]['analytic_neff']
    control.update(rows=slab,analytic=analytic,error_vs_analytic=control['intercept_160_192']-analytic,
                   analytic_limit_gate=control['internal_limit_gate'] and abs(control['intercept_160_192']-analytic)<=LIMIT)
    out={}
    for vendor in DIMENSIONS:
        out[vendor]={}
        for treatment in (FIXED,MATERIALS):
            wave=PORT_WAVE if vendor=='lumerical' else 1.55
            base_row=next(r for r in base['cases'][vendor]['rows'] if r['mesh']==128 and r['treatment']==treatment)
            rows=[base_row]
            for m in (160,192):
                rows.append(tidy_mode(vendor,m,2.5,wave,treatment,False,refs))
                print(vendor,treatment,m,rows[-1]['neff'],flush=True)
            point=next(r for r in independent['cases'][vendor]['rows']
                       if r['mesh']==192 and r['span_um']==4 and r['treatment']==treatment)
            item=modal_limit(rows)
            delta=item['intercept_160_192']-point['neff']
            item.update(rows=rows,mpb_direct_192=point['neff'],direct_192_minus_mpb=rows[-1]['neff']-point['neff'],
                        extrapolated_minus_mpb=delta,within_cross_solver_limit=point['mode_qualified'] and
                        independent['cases'][vendor]['qualified_fine_grid_and_span'] and item['internal_limit_gate']
                        and control['analytic_limit_gate'] and abs(delta)<=LIMIT)
            if vendor=='lumerical':
                target=refs[vendor]['loaded_ring_ports'][0]['neff']
                item.update(filed_mode_index=target,mpb_fine_minus_filed=point['neff']-target,
                            extrapolated_tidy_minus_filed=item['intercept_160_192']-target)
            out[vendor][treatment]=item
    result=dict(method='Diagnostic linear extrapolation in inverse resolution from untouched local Tidy3D modes, per physical model and fixed frequency. No fitted vendor shift. MPB at 192 cells/um supplies the independent direct comparator.',
                gate='At most 0.002 index change between adjacent pair extrapolants, at most 0.002 analytic slab intercept error and at most 0.002 independent-solver difference. The fixed-material MPB mesh/window gate must pass; the published-material MPB value is checked at the finest mesh. The thresholds test this diagnostic, not continuum uncertainty.',
                tidy3d=td.__version__,sources={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('check_straight_registration_refinement.py'),tpath,mpath]},
                analytic_slab=control,cases=out)
    with a.output.open('x') as f:json.dump(result,f,separators=(',',':'),allow_nan=False);f.write('\n')


if __name__=='__main__':main()

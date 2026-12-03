"""Recompute raw and straight-referenced circuit phase directly from measured complex amplitudes."""
import cmath
import json
from pathlib import Path

root=Path(__file__).resolve().parent


def calculate(data):
    refs={(r['mesh'],r['launch'],round(r['wavelength_um'],12)): r for r in data['straight_references']}
    cases={'meep_mesh':('meep20','meep16'),'fdtdx_mesh':('fdtdx20','fdtdx16'),
           'cross_engine_16':('fdtdx16','meep16'),'cross_engine_20':('fdtdx20','meep20')}
    rows=[]
    for port in data['ports']:
        signals={};normalized={}
        for name,row in port['amplitudes'].items():
            solver,mesh=name[:-2],int(name[-2:])
            ref=refs[mesh,port['incoming'],round(port['wavelength_um'],12)]
            signals[name]=complex(*row['signed_device'])
            normalized[name]=signals[name]/complex(*ref[solver+'_H'])
        comparisons={}
        for key,(a,b) in cases.items():
            raw=cmath.phase(signals[a]/signals[b])
            corrected=cmath.phase(normalized[a]/normalized[b])
            original=port['comparisons'][key]
            if abs(raw-original['raw_delta_rad'])>1e-12 or abs(corrected-original['straight_referenced_delta_rad'])>1e-12:
                raise ValueError('The measured amplitudes and phase report disagree.')
            comparisons[key]={'raw_delta_rad':raw,'straight_referenced_delta_rad':corrected,
                              'eligible':original['eligible'],'passes':abs(corrected)<=data['phase_tolerance_rad'] if original['eligible'] else None}
        rows.append(dict(incoming=port['incoming'],outgoing=port['outgoing'],wavelength_um=port['wavelength_um'],comparisons=comparisons))
    summary={}
    for key in cases:
        samples=[r['comparisons'][key] for r in rows]
        summary[key]=dict(eligible=sum(r['eligible'] for r in samples),passing=sum(r['passes'] is True for r in samples),
                          maximum_rad=max(abs(r['straight_referenced_delta_rad']) for r in samples))
        known=data['summary'][key]
        if summary[key]['passing']!=known['passing'] or summary[key]['eligible']!=known['eligible'] or abs(summary[key]['maximum_rad']-known['maximum_rad'])>1e-12:
            raise ValueError('The passing count or maximum differs from the measured report.')
    return dict(summary=summary,ports=rows)


if __name__=='__main__':
    evidence=json.loads((root/'terminal-measurement.json').read_bytes())
    result=calculate(evidence)
    (root/'terminal-recomputed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2))

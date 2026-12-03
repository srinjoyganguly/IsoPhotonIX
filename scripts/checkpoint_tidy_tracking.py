"""Publish only complete and hash-verified bilateral extinction pairs while other eigenproblems run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

PROTOCOL=Path('docs/verification/vector-lossy-tidy-tracking-protocol.json')
SOURCE=Path('scripts/track_open_lossy_tidy.py')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checkpoint(raw,native,output):
    rows=[];pending=[]
    for mesh,offset in ((28,0.),(40,0.),(40,-.25),(40,.25),(80,0.)):
        paths=[raw/f'r{mesh}-offset{offset}-k{k}'/'receipt.json' for k in (0.,.001)]
        present=[p for p in paths if p.is_file()]
        pair=[json.loads(p.read_bytes()) for p in present]
        for p,r in zip(present,pair):
            if r['config']['code_sha256']!=sha(SOURCE) or r['config']['protocol_sha256']!=sha(PROTOCOL) or r['fields_sha256']!=sha(p.with_name('fields.npz')):
                raise ValueError("The signed, full-domain field acquisition is inconsistent.")
        if len(present)!=2:
            partial=dict(resolution=mesh,grid_offset_cells=offset,completed_extinction_stages=len(present))
            if pair:
                partial['measured_single_stages']=pair
            pending.append(partial)
            continue
        idx=[complex(*r['n_complex'][r['selected_candidate']]) for r in pair]
        alpha=4*math.pi/1.55*(idx[1].imag-idx[0].imag)
        row=dict(resolution=mesh,grid_offset_cells=offset,measurements=pair,real_index=idx[0].real,
                 incremental_power_attenuation_per_um=alpha,identity_pass=all(r['identity_pass'] for r in pair))
        if mesh in (28,40):
            refs=[json.loads((native/f'r{mesh}-w3.0-p0.4-k{k}'/'receipt.json').read_bytes()) for k in (0.,.001)]
            ii=[complex(*r['modes'][0]['n_eff']) for r in refs];native_alpha=4*math.pi/1.55*(ii[1].imag-ii[0].imag)
            dn,da=abs(ii[0].real/idx[0].real-1),abs(native_alpha/alpha-1)
            row.update(relative_real_index_error=dn,relative_attenuation_error=da,
                absolute_index_pass=dn<=.005 and row['identity_pass'],absolute_attenuation_pass=da<=.05 and row['identity_pass'])
        rows.append(row)
    if not pending:
        raise ValueError("Use the original registered acquisition for the completed full-domain report.")
    report=dict(protocol_sha256=sha(PROTOCOL),cases=rows,external_mesh=None,pending=pending)
    temp=output.with_suffix('.pending')
    temp.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n');temp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","native","output"):p.add_argument(name,type=Path)
    a=p.parse_args();checkpoint(a.raw,a.native,a.output)

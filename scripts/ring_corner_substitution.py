"""Test preclassified corner-only and complementary substitutions in the filed transverse mode."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_ring_filed_mode import FSP_SHA, ROOT, area_operator, cell_edges, coordinates, numeric, solve, verified
from scripts.loaded_ring_x_registration import digest


def crosses(points,cuts):
    edges=cell_edges(points)
    return np.any([(edges[:-1]<v)&(v<edges[1:]) for v in cuts],axis=0)


def run(project):
    b=verified(project,FSP_SHA)
    c=coordinates(b);y,z,yt,zt=c
    area_masks=[crosses(yy,(3.4,3.8))[:,None]&crosses(zz,(0.,.18))[None,:] for yy,zz in ((yt[1:],z),(y,zt[1:]),(y,z))]
    native=[numeric(b,"index yComp")[1:,:]**2,numeric(b,"index zComp")[:,1:]**2,numeric(b,"index xComp")**2]
    reference=dict(E=[numeric(b,"E yComp")[1:,:],numeric(b,"E zComp")[:,1:]],H=[numeric(b,"H yComp")[:,1:],numeric(b,"H zComp")[1:,:]])
    port=ROOT/"docs"/"verification"/"ring-filed-mode.json"
    base=json.loads(port.read_bytes())
    area=area_operator(c,base["native_core_n"],base["native_substrate_n"])
    rows=[]
    for mask,n,a in zip(area_masks,native,area,strict=True):
        diff=abs(n-a)
        rows.append(dict(corner_cells=int(mask.sum()),over_0p01_corner=int(np.sum(diff[mask]>.01)),
            over_0p01_other=int(np.sum(diff[~mask]>.01)),max_corner_epsilon_delta=float(diff[mask].max()),
            max_noncorners_epsilon_delta=float(diff[~mask].max())))
    ni=base["schemes"]["native_port"]["mode"]["neff"]
    na=base["schemes"]["nominal_area_filed_bulk"]["mode"]["neff"]
    runs={}
    for key,on in (("corner_only",True),("complement_only",False)):
        hybrid=[np.where(mask if on else ~mask,n,a) for mask,n,a in zip(area_masks,native,area,strict=True)]
        runs[key]=solve(hybrid,c,base["wave_um"],reference)["mode"]
    nc=runs["corner_only"]["neff"]; no=runs["complement_only"]["neff"]; frac=(nc-na)/(ni-na)
    return dict(protocol_sha256=digest(ROOT/"docs"/"verification"/"ring-corner-substitution-protocol.json"),
        source_sha256=digest(Path(__file__)),base_receipt_sha256=digest(port),project_sha256=FSP_SHA,
        component_order=["Ey","Ez","Ex"],filed_minus_area=rows,hybrids=runs,
        native_minus_area_neff=ni-na,corner_fraction=frac,native_minus_corner_only=ni-nc,
        signed_nonadditive_index=ni-na-(nc-na)-(no-na),qualified=bool(frac>=.95 and abs(ni-nc)<=.0002),
        scope="Sensitivity to exchange of selected tensor entries in the pinned straight lead. The filed rule for a curved corner and its absolute cavity phase are unmeasured.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.project),indent=2,allow_nan=False)+"\n")

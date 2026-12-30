"""Score both pulse cutoffs against all three registered branches."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import faces_si30 as worker

ref = worker.ref
m = ref.m


def assess(root,history,base,out):
    old24,old32 = ref.full_triplet(history)
    assignment = ref.screen(root,old24)
    clock = json.loads(m.PLAN.with_name('sector-si30-clock.json').read_bytes())
    edition = json.loads((root/'pilot/ok.json').read_bytes())['faces']
    if m.sha(ref.__file__)!=clock['after'] or edition not in (clock['worker'],m.sha(worker.__file__)):
        raise ValueError("Scorer changed")
    stages,rows,detail = {},{},{}
    meshes,angular,pulses = {},{},{}
    for cut in ('base','cut'):
        for r in (24,32,48):
            for j in range(10,17) if (r,cut)==(24,'base') else range(12,15):
                a,d = ref.read(root,r,j,cut)
                if (d['faces']!=edition or d['intervention']!=m.sha(worker.PLAN)
                    or d['material']['error']>1e-10):
                    raise ValueError("Different worker or geometry")
                key = f'{r}-{j}-{cut}'
                rec,x = ref.diagnostics(a)
                detail[key] = dict(data=d,record=rec)
                stages[key] = ref.digest_row(rec,x)
                rows[r,j,cut] = x
                if r==32:
                    angular[key] = ref.matches(old32[:,j-12,None,:],x)
                if r>24:
                    meshes[key] = ref.matches(rows[24 if r==32 else 32,j,cut],x)
                if cut=='cut':
                    pulses[key] = ref.matches(rows[r,j,'base'],x)
    f = np.median(old32[:,1,0])
    prior = ref.diagnostics(ref.read(base,32,13)[0])[1][:,0]
    pilot = json.loads(m.PLAN.with_name("sector-si30-id.json").read_bytes())
    if pilot!=json.loads(json.dumps(ref.screen(base,old24))):
        raise ValueError("Baseline changed")
    count = int(np.sum(abs(rows[32,13,'base'][:,0]-f)<abs(prior-f)))
    support = assignment['eligible']==[13] and count==18 and angular['32-13-base'][0]==108
    def save(path,value):
        with path.open("xb") as stream:
            stream.write(gzip.compress(json.dumps(value,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    local = out.with_suffix('.detail.gz')
    save(local,detail)
    result = dict(code=m.sha(__file__),worker=edition,plan=m.sha(worker.PLAN),
                  detail=m.sha(local),eligible=assignment['eligible'],closer=count,support=support,
                  stages=stages,cartesian=angular,pairs=meshes,pulses=pulses)
    save(out,result)
    print(assignment['eligible'],count,support,angular,meshes,pulses)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','history','base','out'):
        p.add_argument(key,type=Path)
    assess(**vars(p.parse_args()))

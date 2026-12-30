"""First-order sensitivity of the joint pole to residual-sized model error."""
import argparse
from pathlib import Path

import numpy as np

from scripts import review_flux_si30 as f

p = f.p
PLAN = p.PLAN.with_name("condition-si30-protocol.json")


def check(a):
    w = a[(a[:,0]>=40)&(a[:,0]<=140)]
    t = w[:,0]-40
    y = w[:,1:4]/np.linalg.norm(w[:,1:4],axis=0)
    poles = p.nonlinear(t,y)
    m = p.basis(t,poles)
    c = np.linalg.lstsq(m,y,rcond=None)[0]
    residual = np.linalg.norm(y-m@c)
    # Remove variations of all real channel coefficients at fixed poles.
    jac = []
    for i in (0,2):
        angle = m[:,i,None]*c[i+1]-m[:,i+1,None]*c[i]
        line = m[:,i:i+2]@c[i:i+2]
        for derivative in (2*np.pi*angle,-line/2):
            d = t[:,None]*derivative
            jac.append((d-m@np.linalg.lstsq(m,d,rcond=None)[0]).ravel())
    b = np.array(jac).T
    nuisance = b[:,[0,2,3]]
    direction = b[:,1]-nuisance@np.linalg.lstsq(nuisance,b[:,1],rcond=None)[0]
    length = np.linalg.norm(direction)
    if length<1e-10 or residual<1e-14:
        raise ValueError("Unresolved derivative or zero residual")
    amount = residual/length
    k = poles[0,1]
    shifts = [s*(p.nonlinear(t,y+s*amount*direction.reshape(y.shape))[0,1]-k) for s in (-1,1)]
    valid = np.max(abs(np.array(shifts)/amount-1))<=.1
    return [k,residual,amount,*shifts,bool(valid),bool(amount>.05*abs(k))]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--root",type=Path)
    args = parser.parse_args()
    if p.sha(PLAN)!="a73925faaeb192ba3cdcb533ec9d6fbf172874253757d45e08247e0157c13173":
        raise ValueError("Changed sensitivity test")
    data = list(p.inputs())
    if args.root:
        data.extend(f.read(args.root,r,b)[0] for r in (24,32) for b in (False,True))
    rows = list(map(check,data))
    p.save(args.output,dict(script=p.sha(__file__),plan=p.sha(PLAN),fit=p.sha(p.__file__),
          columns="kappa, residual, predicted change, refit excursions minus/plus, linear, sensitive",
          order="Increasing resolution. Isolated then loaded.",rows=rows))
    print(rows)

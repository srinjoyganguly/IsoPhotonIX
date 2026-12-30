"""Independent electric-current clock check against Yee updates and periodic fields."""
import argparse
import cmath
import gzip
import json
import math
from pathlib import Path

from scripts import source_si30 as s

PLAN = s.worker.PLAN.with_name('clock-si30-protocol.json')
sha = s.f.m.sha


def dipole(t):
    phase = -1j*s.OMEGA*(t-80)
    return (1j*cmath.exp(phase-.5*((t-80)/20)**2)/s.OMEGA).real


def test(r):
    dt = .5/r
    src = s.worker.pulse(False).swigobj
    p = dipole(.5*dt)
    current = [src.current((k+.5)*dt,dt).real for k in range(320*r+1)]
    shared = math.fsum(src.dipole((k+.5)*dt).real-src.dipole((k+1.5)*dt).real for k in range(len(current)))
    errors = [v/p-1 for v in (src.dipole(dt/2).real,-sum(current)*dt,-math.fsum(current)*dt,shared)]
    first = []
    native = s.homogeneous(r,False,first)
    def jump(t):
        return .5*r**3*(dipole(t)-dipole(t+dt))
    start = [first[0]/jump(t)-1 for t in (0.,dt/2)]
    periodic = [native/(s.projection(8)*r**3*v/s.EPS)-1 for v in (s.P0,p)]
    return dict(r=r,p=p,current=errors,first=first[0],jump=start,periodic=periodic,
                passed=bool(max(map(abs,errors[:2]+start[1:]))<=1e-9 and abs(periodic[1])<=1e-8))


def verify(baseline):
    s.worker.preflight()
    prior = json.loads(gzip.decompress(baseline.read_bytes()))
    if (sha(PLAN)!='13947798c265c881ddf218a765aabedc83923933e8fade5e5dc61e590807c27c' or
            prior['meta']['plan']!=json.loads(PLAN.read_bytes())['parent'] or prior['script']!=sha(s.__file__)):
        raise ValueError('Source mismatch')
    cases = {r:test(r) for r in (16,20,24,32)}
    rings = []
    for row in prior['forecast']:
        r = row['r']
        expected = prior['projected']*cases[r]['p']*r**3/s.EPS
        error = row['means'][0]/expected-1
        rings.append(dict(r=r,bus=row['bus'],expected=expected,error=error,
                          passed=abs(error)<=(.10 if r<24 else .05)))
    return dict(protocol=sha(PLAN),script=sha(__file__),prior=sha(baseline),cases=cases,rings=rings,
                order='Jump and periodic relative errors at zero then half step. Current order from source-si30.',
                passed=all(c['passed'] for c in [*cases.values(),*rings]))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    s.f.p.save(args.output,verify(args.source))

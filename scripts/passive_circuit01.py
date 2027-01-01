"""Post hoc sensitivity to a rank-one backward block on each measured direction."""
import numpy as np
from scripts import two_mode_weak01 as q


def disk(r,n):
    """[[r,sqrt(n)],[sqrt(n),w]] contractive. Complete the square in det(I-S* S)."""
    a = 1-abs(r)**2
    if not np.all((n>0)&(n<=a)):
        raise ValueError("No excited passive completion")
    return -r.conjugate()*n/a,1-n/a


def safe(z,y,d,parity=False):
    """Sufficient checks over a complex ball. Test both gates if brightness can change."""
    lo = np.maximum(abs(z)-d,0)**2
    hi = (abs(z)+d)**2
    p = abs(y)**2
    angle = abs(np.angle(z*y.conj()))+np.arcsin(np.minimum(1,d/np.maximum(abs(z),1e-100)))
    bright = (p>.02)&(lo>.02)
    if parity:
        return bright&(angle<=.12)
    power = np.maximum(hi-p,p-lo)<=.035
    error = abs(z-y)+d
    return power&(error<=np.where(bright,.06,.04))&((hi<=.02)|(p<=.02)|(angle<=.12))


def inputs():
    rows = q.packet("circuit01-half")["rows"]
    for m,v in q.records().items():
        gain = np.sqrt(q.packet("circuit01-lorentz")["rows"][m]["forecast"]["mirror"]["ratio"])
        ref = q.evaluate(int(m),v)["power"]
        for key,y in q.targets(int(m)).items():
            c = [q.column(v["c"][k])*gain[:,None] for k in key]
            r = [q.column(rows[m+"-"+k]["s"])[:,2:4] for k in key]
            yield np.stack(c,1),np.stack(r,1),y,y+q.column(ref[key]["signed_error"])


def run():
    cols,returns,y,nominal = map(np.concatenate,zip(*inputs()))
    s = np.array([1,-1])[:,None]

    # Global rail parity s flips for the local odd mode.
    def pair(a):
        return a[:,None,:,1]+s*a[:,None,:,0]
    r = pair(returns)
    t = pair(cols)
    u = cols[:,None,:,3]-s*cols[:,None,:,2]
    n = abs(t)**2+abs(u)**2
    c,rho = disk(r,n)
    g = t.prod(2)+u.prod(2)
    h = g**2/n.prod(2)  # squared unconjugated product of the unit through columns
    base = -r.conj()

    def solve(w):
        T = g/(1-h*w.prod(2))
        return T,r[:,:,0]+w[:,:,1]*T*g/n[:,:,1]

    def lanes(a):
        return np.stack((a[:,0]-a[:,1],a.sum(1)),1)/2

    T,R = solve(base)
    q.same(np.column_stack([lanes(T),lanes(R)]),nominal)

    def scores(a,b,x=None,z=None):
        def radius(e):
            return 0. if e is None else e.mean(1,keepdims=True)
        masks = [safe(lanes(a),y[:,:2],radius(x)),safe(lanes(b),y[:,2:],radius(z)),
                 safe(a,y[:,1,None]+s.T*y[:,0,None],0. if x is None else x,parity=True)]
        return [int(p.sum()) for p in masks]

    samples = {"centre":solve(c)}
    for f in (.25,.5,1):
        for name,phase in zip(("east","west","north","south"),(1,-1,1j,-1j)):
            for label,sign in (("same",1),("opposed",s)):
                samples[f"{name}-{int(f*100)}-{label}"] = solve(c+rho*f*phase*sign)
    report = {"original":scores(T,R)}
    report.update({k:scores(*v) for k,v in samples.items()})
    for f in (1,.5,.25,.125,.0625):
        # M bounds |w|, D bounds |w-base|, and E bounds the feedback change.
        M = abs(base+f*(c-base))+f*rho
        D = f*(abs(c-base)+rho)
        K = abs(h)*M.prod(2)
        if not np.all(K<1):
            raise ValueError("Feedback bound")
        E = abs(h)*(D*M[:,:,::-1]+abs(base)*D[:,:,::-1]).min(2)
        dt = abs(T)*E/(1-K)
        dr = abs(g)*(D[:,:,1]*abs(T)+M[:,:,1]*dt)/n[:,:,1]
        if f==1:
            for a,b in samples.values():
                if (abs(a-T)>dt+1e-11).any() or (abs(b-R)>dr+1e-11).any():
                    raise ValueError("Disk estimate")
        report["bound "+str(f)] = scores(T,R,dt+1e-11,dr+1e-11)
    return report


if __name__=="__main__":
    for name,counts in run().items():
        print(name,*counts)

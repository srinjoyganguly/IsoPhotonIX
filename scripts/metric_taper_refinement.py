"""Refine only the longitudinal interior of the 50 µm straight taper at fixed 20 nm tooth mesh."""
from pathlib import Path
import numpy as np

STUDY = "taper-interior-40nm"
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/verification/finite-fiber-taper-axial-protocol.json"


def physical_grid(x):
    x = np.asarray(x)
    left, right = (int(np.argmin(abs(x-v))) for v in (-49.6,-9.5))
    if not (x[left]<-49.4 and x[right]<-9.3 and 0<left<right<len(x)-1):
        raise ValueError("A full straight taper with the registered terminal and fiber support is required")
    lo,hi=x[left],x[right]
    edges = np.linspace(lo,hi,16385)
    # Grade back to the original left and right cell sizes to keep the two shoulders smooth.
    target = np.maximum(.040,np.maximum(x[left]-x[left-1]-.12*(edges-lo),
                                         x[right+1]-x[right]-.12*(hi-edges)))
    integral=np.r_[0.,np.cumsum(np.diff(edges)*.5*(1/target[:-1]+1/target[1:]))]
    count=int(np.ceil(integral[-1]))
    inner=np.interp(np.linspace(0,integral[-1],count+1),integral,edges)
    refined=np.r_[x[:left],inner,x[right+1:]]
    np.testing.assert_array_equal(refined[:left+1],x[:left+1])
    np.testing.assert_array_equal(refined[-(len(x)-right):],x[right:])
    width=np.diff(refined)
    joins=width[max(left-1,0):left+count+1]
    if max(np.max(joins[1:]/joins[:-1]),np.max(joins[:-1]/joins[1:]))>1.15:
        raise ValueError("The proposed taper shoulder creates an unregistered abrupt mesh transition")
    return refined

"""Independent periodic lead basis for the registered transverse overlap diagnostic."""
from pathlib import Path
import sys

import numpy as np
from scripts import aperture_mat01 as a


def measure(sim, x, frequency, r, y, z):
    import meep as mp
    mode = sim.get_eigenmode(frequency, mp.X, mp.Volume(**a.plane(x)), 1, mp.Vector3(),
                             parity=mp.EVEN_Z, resolution=2*r, eigensolver_tol=1e-12)
    anchor = mode.amplitude(mp.Vector3(x,a.Y,0),mp.Ey)
    if not anchor:
        raise ValueError("Zero phase reference")
    fields = np.array([[[mode.amplitude(mp.Vector3(x,u,v),c) for v in z] for u in y]
                       for c in (mp.Ey,mp.Ez,mp.Hy,mp.Hz)])
    fields *= abs(anchor)/anchor
    return fields, [mode.freq,mode.k.x/frequency,mode.group_velocity]


def acquire(root, r):
    stamp = a.identity()
    a.verify_pilots(root, stamp)
    sim = a.build(r,"g64")
    y,z,w = a.grid(sim)
    sections = [measure(sim,x,int(case[1:])/100,r,y,z) for case in a.GUIDE for x in a.X]
    fields = np.array([v for v,_ in sections]).reshape(3,2,4,len(y),len(z))
    info = np.array([v for _,v in sections]).reshape(3,2,3)
    digest = a.save(root/f"basis{r}.npz", fields=fields, info=info, y=y, z=z, w=w)
    a.f.write(root/f"basis{r}.json", dict(stamp,basis=a.f.sha(__file__),r=r,sha=digest))
    print(info)
    print("imag/real", np.linalg.norm(fields.imag)/np.linalg.norm(fields.real))


if __name__ == "__main__":
    acquire(Path(sys.argv[1]), int(sys.argv[2]))

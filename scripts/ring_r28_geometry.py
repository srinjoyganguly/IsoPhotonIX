"""Rebuild physical r28 ring sections, curved dielectric and independent area/clock witnesses."""
import json
import math
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, SHIFTS, archive, digest
from scripts.curved_ring_coupler import tempfile_file

PROTOCOL=Path("docs/verification/ring-r28-independent-protocol.json")


def configuration(role):
    from scripts.calibrate_loaded_ring3d import geometry
    previous,previous_file=archive(24)
    base=previous["physical_model"]
    g=geometry("lumerical",28,.65,1.8,"reciprocal-wall")
    for k in ("vendor","radius_um","width_um","height_um","edge_gap_um","bus_y_um","top_index","substrate_index","silicon_index","pml_um","ring_interface"):
        if g[k]!=base[k]:raise ValueError("Physical input differs from the acquired parent: "+k)
    g["ring_x_shift_cells"]=SHIFTS[role]
    g["pulse_end_um_c"]=12/.14
    if role=="top-reference":
        g["ports"]=[g["ports"][i] for i in (2,3,0,1)]
    return dict(name=f"r28-{role}-t1",role=role,geometry=g,duration_um_c=150. if "reference" in role else 3200.,
                geometry_parent=previous_file.name,geometry_parent_sha256=digest(previous_file),
                protocol_sha256=digest(ROOT/PROTOCOL))


def certify(data):
    from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,geometry,lateral_fraction,permittivity
    from scripts.native_ring_matched_wall import store_links
    from scripts.ring_wall_tensor import wall_inverse
    qual=ROOT/"docs/verification/ring-matched-wall.json"
    if not json.loads(qual.read_bytes())["admit_full_gpu"]:
        raise ValueError("Curved edge operator lacks independent field qualification.")
    cases={}
    for role in ("bottom-reference","top-reference","plus-half"):
        g=configuration(role)["geometry"]
        h=1/g["resolution"]
        if tuple(g["shape"])!=(332,306,96):raise ValueError("Unexpected 3D grid.")
        dt=.99*h/math.sqrt(3)
        stride=int(.20/dt)
        duration=150 if "reference" in role else 3200
        steps=round(duration/dt)//stride*stride
        if steps!=(7344 if "reference" in role else 156753):
            raise ValueError("Independent source clock check failed.")
        inv=wall_inverse(g,"reference" in role,disk_fractions,lateral_fraction,permittivity)
        planes=[p[0] for p in g["ports"]]
        xp=[(v-g["shape"][0]/2)*h for v in planes]
        if not np.allclose(xp,[-108*h,108*h,-108*h,108*h],atol=1e-12,rtol=0):
            raise ValueError("Physical observation plane differs.")
        origin=g["source_x"]
        for j in [origin,*planes]:
            if np.any(inv[[1,3],j]) or not np.array_equal(inv[:,j],inv[:,origin]):
                raise ValueError("A source or observation plane intersects nonuniform ring material.")
        row=dict(material_sha256=fingerprint(inv),port_eps_sha256=fingerprint(1/inv[[0,4,8],origin]),
                 plane_x_um=xp,time_steps=steps,native_dt_um_over_c=dt)
        if role=="plus-half":
            x=(np.arange(g["shape"][0])-g["shape"][0]/2-g["ring_x_shift_cells"])*h
            y=(np.arange(g["shape"][1])-g["shape"][1]/2)*h
            r,w=g["radius_um"],g["width_um"]
            annulus=disk_fractions(x,y,h,r+w/2)-disk_fractions(x,y,h,r-w/2)
            area=annulus.sum()*h*h
            exact=2*np.pi*r*w
            if abs(area/exact-1)>1e-6:raise ValueError("Native ring fill area differs from analytic CAD.")
            links,operator=store_links(data/"wall",g,inv,disk_fractions,lateral_fraction,fingerprint)
            row.update(area_um2=float(area),analytic_area_um2=float(exact),new_links_sha256=fingerprint(links),operator=operator)
            del links
        cases[role]={"0.5":row}
        del inv
    if len({v["0.5"]["port_eps_sha256"] for v in cases.values()})!=1:
        raise ValueError("Reference and device source cross sections differ.")
    g=geometry("lumerical",24,.65,1.8,"reciprocal-wall")
    inv=wall_inverse(g,False,disk_fractions,lateral_fraction,permittivity)
    links,witness=store_links(data/"wall",g,inv,disk_fractions,lateral_fraction,fingerprint)
    record=dict(mesh=28,protocol_sha256=digest(ROOT/PROTOCOL),frozen_sources_sha256=digest(ROOT/"vertical-manifest.json"),
                static_qualification_sha256=digest(qual),admission_device_operator_sha256=witness["new_links_sha256"],cases=cases)
    payload=(json.dumps(record,indent=2,allow_nan=False)+"\n").encode()
    target=data/"certificate.json"
    if target.exists():
        if target.read_bytes()!=payload:raise ValueError("Conflicting r28 material certificate.")
    else:
        with tempfile_file(target,"wb") as stream:stream.write(payload)
    return record


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    print(certify(a.data.resolve())["frozen_sources_sha256"])

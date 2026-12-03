"""Build and certify bounded shared Maxwell links on the real finite-height annulus."""
import json
import os
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest,key,read
from scripts.matched_reciprocal_wall import constrained_links
from scripts.reciprocal_ring_wall import OFFSETS,reciprocal_links


def operator(g,inverse,disks,strips,fingerprint):
    dx=1/g["resolution"];nx,ny,nz=g["shape"]
    rad,width,height,bus=(g[k] for k in ("radius_um","width_um","height_um","bus_y_um"))
    si,ox,air=(g[k]**2 for k in ("silicon_index","substrate_index","top_index"))
    initial,info=reciprocal_links(inverse,1/si,1/min(ox,air))
    previous_hash=fingerprint(initial);mid_initial=initial[:,:,:,nz//2].copy()
    frac=[];norm=[];active=[]
    for c in (0,1):
        x=(np.arange(nx)-nx/2+.5*(c==0)-g.get("ring_x_shift_cells",0.))*dx
        y=(np.arange(ny)-ny/2+.5*(c==1))*dx
        ann=disks(x,y,dx,rad+width/2)-disks(x,y,dx,rad-width/2)
        ann=np.where(ann<1e-10,0,np.where(ann>1-1e-10,1,ann))
        straight=strips(x,y,dx,rad,width,bus,True,"exact-area")
        if np.any((straight>1e-10)&(ann>1e-10)):raise ValueError("Overlapping annulus and strip dual cells.")
        xx,yy=np.meshgrid(x,y,indexing="ij");rho=np.hypot(xx,yy)
        wall=(ann>0)&(ann<1)
        # The immediate neighbors of a curved edge use its local annular radial frame.
        near=abs(rho-rad)<width/2+2*dx
        normal_x=np.where(near,xx/np.maximum(rho,dx),0.)
        normal_y=np.where(near,yy/np.maximum(rho,dx),1.)
        active.append(wall);frac.append(np.clip(ann+straight,0,1));norm.append((normal_x,normal_y))
    z=(np.arange(nz)-nz/2-g.get("vertical_center_shift_cells",0))*dx
    bottom=z-dx/2;top=z+dx/2
    slab=np.clip(np.minimum(top,height/2)-np.maximum(bottom,-height/2),0,dx)/dx
    below=np.clip((-height/2-bottom)/dx,0,1)
    planes=(g["source_x"],*(p[0] for p in g["ports"]))
    memo={};changes=0;largest=0.;plane_difference=0.;pair_bound=0.
    for k,(s,b) in enumerate(zip(slab,below,strict=True)):
        if s<=1e-12:continue
        old=initial[:,:,:,k].copy()
        xx=inverse[0,:,:,k].astype(float);yy=inverse[4,:,:,k].astype(float)
        stamp=(fingerprint(xx),fingerprint(yy),fingerprint(old),float(s),float(b))
        if stamp not in memo:
            new,fit=constrained_links(frac[0],frac[1],*norm[0],*norm[1],xx,yy,old,si,air,
                slab=s,below=b,eps_sub=ox,curved_x=active[0],curved_y=active[1])
            new=new.astype(np.float32)
            memo[stamp]=(new,fit)
        new,fit=memo[stamp];delta=abs(new-old)
        changes+=int(np.count_nonzero(delta));largest=max(largest,float(delta.max()))
        plane_difference=max(plane_difference,float(delta[:,list(planes)].max()))
        for j,(sx,sy) in enumerate(OFFSETS):
            mask=active[0]|np.roll(active[1],(-sx,-sy),(0,1))
            if (delta[j][~mask]>0).any():raise ValueError("Link changed outside the annular interface.")
            partner=np.roll(yy,(-sx,-sy),(0,1));edge=4*new[j].astype(float)
            cap_low=np.maximum(xx-1/si,0)*np.maximum(partner-1/si,0)
            cap_hi=np.maximum(1/air-xx,0)*np.maximum(1/air-partner,0)
            pair_bound=min(pair_bound,float(np.min(np.minimum(cap_low,cap_hi)-edge**2)))
        initial[:,:,:,k]=new
    if changes==0 or plane_difference!=0 or pair_bound < -2e-7:
        raise ValueError("The native wall mutation failed its unchanged planes, positivity, or changed-link checks.")
    info.update(method="local Maxwell tangential-E and normal-D constrained reciprocal links",
        original_links_sha256=previous_hash,new_links_sha256=fingerprint(initial),
        original_midplane_links_sha256=fingerprint(mid_initial),new_midplane_links_sha256=fingerprint(initial[:,:,:,nz//2]),
        changed_links=changes,max_changed_inverse_epsilon=largest,source_and_port_max_change=plane_difference,
        worst_rounded_pair_determinant_margin=pair_bound,unique_slice_fits=[m[1] for m in memo.values()])
    return initial,info


def store_links(root,g,inverse,disks,strips,fingerprint):
    tag=f"r{g['resolution']}-x{g.get('ring_x_shift_cells',0.):g}-z{g.get('vertical_center_shift_cells',0.):g}"
    meta=root/(tag+".json");archive=root/(tag+".npz")
    mat=fingerprint(inverse)
    if meta.is_file():
        stored=json.loads(meta.read_bytes())
        if stored["input_sha256"]!=mat or stored["archive_sha256"]!=digest(archive):
            raise ValueError("Cached link material or numerical payload differs.")
        with np.load(archive,allow_pickle=False) as a:links=a["links"]
        info=stored["operator"]
        if links.dtype!=np.float32 or list(links.shape)!=[4,*g["shape"]] or fingerprint(links)!=info["new_links_sha256"]:
            raise ValueError("Trilinear native curl links do not match their certification.")
        return links,info
    links,info=operator(g,inverse,disks,strips,fingerprint)
    root.mkdir(parents=True,exist_ok=True)
    with archive.open("xb") as f:np.savez_compressed(f,links=links)
    with meta.open("x") as f:json.dump(dict(input_sha256=mat,archive_sha256=digest(archive),operator=info),f,allow_nan=False)
    return links,info


def certified_links(g,inverse,disks,strips,fingerprint):
    root=Path(os.environ["ISOPHOTONIX_RING_LINK_DIRECTORY"])
    tag=f"r{g['resolution']}-x{g.get('ring_x_shift_cells',0.):g}-z{g.get('vertical_center_shift_cells',0.):g}"
    if not (root/(tag+".json")).is_file():raise ValueError("Missing CPU-certified curved-wall operator.")
    return store_links(root,g,inverse,disks,strips,fingerprint)


def certify(data,baseline):
    from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,geometry,lateral_fraction,permittivity
    from scripts.ring_vertical_device import PROTOCOL,ROLES,cfg
    from scripts.ring_wall_tensor import wall_inverse
    pre=ROOT/"docs/verification/ring-matched-wall.json"
    if not json.loads(pre.read_bytes())["admit_full_gpu"]:raise ValueError("Static physical wall qualification failed.")
    cases={}
    mesh=json.loads((baseline/"certificate.json").read_bytes()).get("mesh",24)
    for role in ROLES:
        old,raw=read(baseline,key(mesh,role));g=cfg(role,.5)["geometry"]
        if g!=old["config"]["geometry"]:raise ValueError("The previously measured physical geometry differs.")
        inv=wall_inverse(g,"reference" in role,disk_fractions,lateral_fraction,permittivity)
        mat=fingerprint(inv);src=1/inv[[0,4,8],g["source_x"]]
        with np.load(raw,allow_pickle=False) as z:
            if mat!=old["native"]["material_sha256"] or not np.array_equal(src,z["permittivity_cross_section"]):
                raise ValueError("Parent 3D material or exact source section changed.")
            row=dict(material_sha256=mat,port_eps_sha256=fingerprint(src),plane_x_um=old["native_port_planes_x_um"],
                parent_receipt_sha256=digest(baseline/(key(mesh,role)+".json")),parent_arrays_sha256=old["arrays_sha256"])
            if role=="plus-half":
                links,cert=store_links(data/"wall",g,inv,disk_fractions,lateral_fraction,fingerprint)
                if fingerprint(z["reciprocal_links_midplane"])!=cert["original_midplane_links_sha256"]:
                    raise ValueError("Previous acquisition used a different native edge operator.")
                row.update(new_links_sha256=cert["new_links_sha256"],operator=cert)
                del links
        cases[role]={"0.5":row}
        del inv
    probe=geometry("lumerical",16 if mesh==20 else 20,.65,1.8,"reciprocal-wall")
    inv=wall_inverse(probe,False,disk_fractions,lateral_fraction,permittivity)
    links,probe_info=store_links(data/"wall",probe,inv,disk_fractions,lateral_fraction,fingerprint)
    del links,inv
    out=dict(mesh=mesh,admission_device_operator_sha256=probe_info["new_links_sha256"],protocol_sha256=digest(ROOT/PROTOCOL),frozen_sources_sha256=digest(ROOT/"vertical-manifest.json"),
        static_qualification_sha256=digest(pre),cases=cases)
    target=data/"certificate.json"
    if target.exists() and json.loads(target.read_bytes())!=out:raise ValueError("Existing certificate differs.")
    target.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

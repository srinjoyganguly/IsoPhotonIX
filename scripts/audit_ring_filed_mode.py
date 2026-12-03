"""Independently reconstruct the pinned Ansys port from its stored, staggered material tensor."""
import argparse
import json
import re
import struct
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scripts.audit_ring_vendor_project import FSP_SHA, array, scalar, verified
from scripts.loaded_ring_x_registration import ROOT, digest


def numeric(data, label, start=0):
    tag = label.encode() + b"\0"
    p = data.index(tag, start) + len(tag)
    count, ndim = struct.unpack_from("<2I", data, p)
    if ndim not in (2, 4):
        raise ValueError(f"Invalid dimension count for {label}")
    *dims, real, unit = struct.unpack_from(f"<{ndim+2}I", data, p+8)
    if int(np.prod(dims)) != count or real not in (0, 1) or unit != 1:
        raise ValueError(f"Invalid native record for {label}")
    raw = np.frombuffer(data, "<f8", count*(2-real), p+4*(ndim+4))
    values = raw if real else raw[:count] + 1j*raw[count:]
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite field or coordinate for {label}")
    return values.reshape(dims, order="F").squeeze()


def overlap(a, b, weights):
    inner = sum(np.sum(x.conj()*y*w) for x,y,w in zip(a,b,weights, strict=True))
    norm = lambda v: sum(np.sum(abs(x)**2*w) for x,w in zip(v,weights, strict=True))
    return float(abs(inner)/(norm(a)*norm(b))**.5)


def cell_edges(points):
    return np.r_[1.5*points[0]-.5*points[1], (points[1:]+points[:-1])/2, 1.5*points[-1]-.5*points[-2]]


def weights(y,z):
    return np.diff(cell_edges(y))[:,None]*np.diff(cell_edges(z))[None,:]


def coordinates(data):
    axis = lambda key: numeric(data, "index "+key)*1e6
    y,z = (axis(a+"CoordOfXComp") for a in "yz")
    yt,zt = axis("yCoordOfYComp"),axis("zCoordOfZComp")
    for p,t in ((y,yt),(z,zt)):
        if len(t)!=len(p)+1 or min(np.diff(p))<=0 or not np.allclose(t[1:-1],(p[1:]+p[:-1])/2,atol=1e-12,rtol=0):
            raise ValueError("Staggered source coordinates are incompatible with the native primal grid.")
    return y,z,yt,zt


def area_operator(coords, silicon, oxide):
    y,z,yt,zt = coords
    def fill(points,low,high):
        e=cell_edges(points)
        return np.maximum(0,np.minimum(e[1:],high)-np.maximum(e[:-1],low))/np.diff(e)
    result=[]
    for component,yy,zz in (("y",yt[1:],z),("z",y,zt[1:]),("x",y,z)):
        fy=fill(yy,3.4,3.8)[:,None]
        core_z=fill(zz,0,.18)[None,:]
        sub_z=fill(zz,-np.inf,0)[None,:]
        si,ox=silicon**2,oxide**2
        if component=="y":
            mixed=1/(fy/si+1-fy)
            eps=ox*sub_z+core_z*mixed+1-sub_z-core_z
        elif component=="z":
            outside=1/(sub_z/ox+1-sub_z)
            inside=1/(sub_z/ox+core_z/si+1-sub_z-core_z)
            eps=fy*inside+(1-fy)*outside
        else:
            eps=1+(ox-1)*sub_z+(si-1)*fy*core_z
        result.append(eps)
    return result


def solve(eps, coords, wave, reference):
    from tidy3d import ModeSpec
    from tidy3d.components.mode.solver import compute_modes
    y,z,yt,zt=coords
    grid=[np.r_[y,2*yt[-1]-y[-1]],np.r_[z,2*zt[-1]-z[-1]]]
    zeros=np.zeros_like(eps[0]); uu,vv,ww=eps
    mat=[uu,zeros,zeros,zeros,vv,zeros,zeros,zeros,ww]
    fields,indices,kind=compute_modes(eps_cross=mat,coords=grid,freq=299792458e6/wave,
        mode_spec=ModeSpec(num_modes=4,num_pml=(0,0),precision="double"),precision="double",direction="+")
    ew=[weights(yt[1:],z),weights(y,zt[1:])]
    hw=ew[::-1]
    candidates=[]
    for j,n in enumerate(indices):
        E=list(fields[0,:2,:,:,0,j]); H=list(fields[1,:2,:,:,0,j])
        powers=[float(np.sum(abs(f)**2*w)) for f,w in zip(E,ew)]
        edge=[abs(f)**2*w for f,w in zip(E,ew)]
        edge_fraction=sum(f.sum()-f[1:-1,1:-1].sum() for f in edge)/sum(powers)
        candidates.append(dict(neff=float(n.real),imag_neff=float(n.imag),TE_fraction=powers[0]/sum(powers),
            native_E_overlap=overlap(E,reference["E"],ew),native_H_overlap=overlap(H,reference["H"],hw),
            edge_E_norm_fraction=float(edge_fraction)))
    mode=[c for c in candidates if c["neff"]>1.4441 and abs(c["imag_neff"])<1e-8 and c["TE_fraction"]>.60]
    if len(mode)!=1:
        raise ValueError(f"Ambiguous silicon-guided quasi-TE candidate set {candidates}")
    return dict(mode=mode[0],candidates=candidates,medium_format=kind)


def field_equations(data,coord,wave):
    # Faraday (z) and Ampere (y) for exp(+i beta x - i omega t) at common Ey/Hz sites.
    y,z,yt,zt=coord
    ey=numeric(data,"E yComp")[1:-1]
    hz=numeric(data,"H zComp")[1:-1]
    eps_y=numeric(data,"index yComp")[1:-1]**2
    dy_ex=np.diff(numeric(data,"E xComp"),axis=0)/np.diff(y)[:,None]
    dz_hx=np.diff(numeric(data,"H xComp")[1:-1],axis=1)/np.diff(zt)[None,:]
    k0=2*np.pi/wave
    z0=376.730313668   # free-space impedance, ohm
    w=weights(yt[1:-1],z)
    equations={}
    for name,v,rhs in (("faraday_z",ey,z0*hz-1j*dy_ex/k0),
                       ("ampere_y",hz,eps_y*ey/z0-1j*dz_hx/k0)):
        n=np.sum(w*v.conj()*rhs)/np.sum(w*abs(v)**2)
        resid=np.sqrt(np.sum(w*abs(rhs-n*v)**2)/np.sum(w*abs(rhs)**2))
        equations[name]=dict(neff=float(n.real),imag_neff=float(n.imag),relative_residual=float(resid))
    return equations


def common_ports(data,coord):
    starts=[m.start() for m in re.finditer(b"freqEHnx0\0",data)]
    if len(starts)!=4:
        raise ValueError("Expected four stored port-mode field blocks.")
    from scipy.interpolate import RegularGridInterpolator
    yp,zp,yt,zt=coord
    first=None; rows=[]
    for i,start in enumerate(starts,1):
        monitor=data.index(f"::port {i} Mode Expansion Monitor".encode(),start)
        def axis(k):
            p=data.index((k+"Matrix").encode()+b"\0",monitor)
            return numeric(data,k,p+len(k)+7)*1e6
        y,z=(axis(a) for a in "yz")
        w=weights(y,z)
        e=[numeric(data,"E1"+k,start) for k in "yz"]; h=[numeric(data,"H1"+k,start) for k in "yz"]
        if first is None:
            coords=np.stack(np.meshgrid(y,z,indexing="ij"),axis=-1)
            def at_monitor(field,k,a,b):
                arr=numeric(data,field+" "+k+"Comp")
                return RegularGridInterpolator((a,b),arr,bounds_error=True)(coords)
            source_e=[at_monitor("E","y",yt,zp),at_monitor("E","z",yp,zt)]
            source_h=[at_monitor("H","y",yp,zt),at_monitor("H","z",yt,zp)]
            first=(y,z,source_e,source_h)
        y0,z0,e0,h0=first
        lower=i in (2,4)
        # Physical lateral mirror. A polar vector flips Ey, an axial vector flips Hz.
        if lower:
            if not np.allclose(-y[::-1],y0,atol=1e-10,rtol=0):
                raise ValueError("Cannot reflect the measured coordinates.")
            e=[-e[0][::-1],e[1][::-1]]; h=[h[0][::-1],-h[1][::-1]]; w=w[::-1]
        if not np.allclose(z,z0,atol=1e-10,rtol=0):
            raise ValueError("Vertical monitor grid differs")
        rows.append(dict(port=i,neff=float(array(data,"neff",monitor)[0].real),
            common_grid_E_overlap=overlap(e,e0,[w,w]),common_grid_H_overlap=overlap(h,h0,[w,w])))
    return rows


def run(path):
    data=verified(path,FSP_SHA)
    coord=coordinates(data)
    fld=lambda name,axis:numeric(data,name+" "+axis+"Comp")
    reference=dict(E=[fld("E","y")[1:,:],fld("E","z")[:,1:]],
                   H=[fld("H","y")[:,1:],fld("H","z")[1:,:]])
    eps=[fld("index","y")[1:,:]**2,fld("index","z")[:,1:]**2,fld("index","x")**2]
    y,z,yt,zt=coord
    if any(f.shape!=(len(y),len(z)) for f in (*eps,*reference['E'],*reference['H'])):
        raise ValueError("Wrong aligned transverse dimensions.")
    wave=299792458e6/scalar(data,"modeFrequency",1,data.index(b"freqNumberOfModes\0"))
    si=float(np.sqrt(max(f.max() for f in eps)))
    ox=float(np.sqrt(eps[2][len(y)//2,0]))
    if not (3.4<si<3.6 and 1.4<ox<1.5):
        raise ValueError("Expected silicon-on-oxide")
    runs={k:solve(mat,coord,wave,reference) for k,mat in (
        ("native_port",eps),("nominal_area_filed_bulk",area_operator(coord,si,ox)),
        ("nominal_area_fixed_bulk",area_operator(coord,3.48,1.44)))}
    ports=common_ports(data,coord)
    mode=runs["native_port"]["mode"]
    for p in ports:
        p["reconstruction_minus_filed_neff"]=mode["neff"]-p["neff"]
        p["qualified"]=bool(abs(p["reconstruction_minus_filed_neff"])<=.002 and mode["native_E_overlap"]>=.95
                            and p["common_grid_E_overlap"]>=.95)
    return dict(project_sha256=FSP_SHA,source_sha256=digest(Path(__file__)),tidy3d=version("tidy3d"),wave_um=wave,
        curl_checks=field_equations(data,coord,wave),shape=[len(y),len(z)],native_core_n=si,native_substrate_n=ox,schemes=runs,ports=ports,
        protocols={p:digest(ROOT/"docs"/"verification"/p) for p in ("ring-filed-mode-protocol.json","ring-filed-mode-controls.json")},
        boundary="Independent solver with outer PEC, no PML. Edge sample electric norm bounds field amplitude only.",
        scope="The driven source contains staggered native tensors. Four monitors supply colocalized exported modal fields. The absolute cavity model and spectrum revision are separate questions.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    opts=parser.parse_args()
    result=run(opts.project)
    opts.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

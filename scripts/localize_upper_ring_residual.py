"""Examine the measured fields left outside the fixed curved two-direction representation."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction_analysis import DX,group_error,norm_flux,power_form,regions
from scripts.loaded_ring_x_registration import digest
from scripts.qualify_ring_upper_response import CROPS,WINDOWS,SIDES,WAVELENGTHS,external,load_fields,serial
from scripts.upper_ring_network import measure_tangent,normalized_modes

PROTO=Path("docs/verification/ring-notch-residual-protocol.json")
NAMES=("silicon","substrate","top","lateral_air","outer_aperture_rim","radially_inward","radially_outward")


def linear_overlap(centers,lo,hi):
    return np.clip(np.minimum(centers+DX/2,hi)-np.maximum(centers-DX/2,lo),0,DX)/DX


def masks(g,x,z,side,crop):
    radius=g["radius_um"];width=g["width_um"];height=g["height_um"]
    sign=1 if side=="east" else -1
    position=(x-sign*radius)*sign
    xcore=linear_overlap(position,-width/2,width/2)[:,None]
    zcore=linear_overlap(z,-height/2,height/2)[None,:]
    sub=linear_overlap(z,-np.inf,-height/2)[None,:]
    top=linear_overlap(z,height/2,np.inf)[None,:]
    shape=(len(x),len(z));silicon=xcore*zcore
    fs={"silicon":silicon,"substrate":np.broadcast_to(sub,shape),"top":np.broadcast_to(top,shape),
        "lateral_air":(1-xcore)*zcore,"radially_inward":np.broadcast_to(linear_overlap(position,-np.inf,-width/2)[:,None],shape),
        "radially_outward":np.broadcast_to(linear_overlap(position,width/2,np.inf)[:,None],shape)}
    edge=np.ones(shape) if crop==0 else np.zeros(shape)
    if crop==0:edge[4:-4,4:-4]=0
    fs["outer_aperture_rim"]=edge
    if np.max(abs(sum(fs[k] for k in NAMES[:4])-1))>1e-12 or abs(silicon.sum()*DX*DX-width*height)>1e-12:
        raise ValueError("Residual masks do not partition the physical material plane.")
    return fs


def diagnose(target,fitted,coefs,fs):
    err=target-fitted;groups={}
    for label,b in (("E",slice(0,2)),("H",slice(2,4))):
        density=np.sum(abs(err[b])**2,axis=0);total=density.sum()
        if not np.isfinite(total) or total<=1e-30:raise ValueError("No finite profile residual.")
        components=abs(err[b])**2
        groups[label]=dict(relative_norm=float(np.sqrt(total/np.sum(abs(target[b])**2))),
            region_shares={name:float(np.sum(fs[name]*density)/total) for name in NAMES},
            component_shares=np.sum(components,axis=(1,2))/total)
    denom=float(sum(abs(coefs)**2))
    signed=(norm_flux(target)-norm_flux(fitted))/denom
    pure=norm_flux(err)/denom
    mix=2*power_form(err,fitted).real/denom
    closure=abs(signed-pure-mix)
    if closure>1e-10:raise ArithmeticError("Measured signed residual flux terms do not close.")
    return dict(groups=groups,relative_combined=group_error(target,fitted),signed_difference=signed,
                pure_residual_flux=pure,coherent_flux=mix,signed_closure=closure),err


def overlap(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    if den<=1e-30:raise ValueError("A residual overlap has an unresolved input.")
    return float(min(1.,abs(np.vdot(a,b))/den))


def run(data,prior,baseline,certificate,receipt,output):
    primary=json.loads(receipt.read_bytes())
    refs,live,_,_,_,refmax,_=load_fields(data,prior,baseline,certificate)
    ext=external(live,refmax);full={};maps={};collected={};overview=[]
    for k,w in enumerate(WAVELENGTHS):
        trace={}
        for crop in CROPS:
            sl=slice(crop,-crop) if crop else slice(None)
            for window in WINDOWS:
                sample={};resids={}
                for side_idx,s in enumerate(SIDES):
                    ref=tuple(regions(refs[s+"-"+q][1],s,crop,window,k) for q in ("plus","minus"))
                    b=normalized_modes(*ref)
                    for drive,(meta,a) in live.items():
                        field=regions(a,s,crop,window,k)/ext[drive][0][window,k]
                        r=measure_tangent(field,*ref)
                        if not r["usable"]:raise ValueError("Primary tangent representation unavailable in this diagnostic.")
                        coefs=r["flux_coefficients"]
                        fitted=np.einsum("i,icxz->cxz",coefs,b[:,1])
                        mi=1+3*side_idx;x=a["surface_x_um"][mi,sl];z=a["surface_z_um"][mi,sl]
                        fs=masks(meta["config"]["geometry"],x,z,s,crop)
                        stats,err=diagnose(field[1],fitted,coefs,fs)
                        if abs(stats["relative_combined"]-r["primary_heldout"])>1e-11:
                            raise ValueError("Reconstructed field error no longer matches the primary rejection.")
                        sample[drive+"/"+s]=stats
                        if drive in ("dual-notch-left","bare-notch-left","dual-left","bare-left"):resids[drive,s]=err
                        collected.setdefault((drive,s),[]).append(stats)
                        if k==3 and crop==0 and window==2:
                            name=drive+"_"+s
                            maps[name+"_native"]=field[1];maps[name+"_fitted"]=fitted;maps[name+"_x_um"]=x;maps[name+"_z_um"]=z
                correlations={}
                for s in SIDES:
                    for tag,pair in (("notched",("dual-notch-left","bare-notch-left")),("ordinary",("dual-left","bare-left"))):
                        for group,sel in (("E",slice(0,2)),("H",slice(2,4))):
                            correlations[f"{tag}_{s}_{group}"]=overlap(resids[pair[0],s][sel],resids[pair[1],s][sel])
                trace[crop,window]={"sample":sample,"spatial_correlation":correlations}
        final=trace[0,2];corr=final["spatial_correlation"]
        overview.append({"wavelength_nm":round(w*1000,9),
            "notch_EH_overlap_range_each_crop_window":{s:{g:[min(t["spatial_correlation"][f"notched_{s}_{g}"] for t in trace.values()),
                        max(t["spatial_correlation"][f"notched_{s}_{g}"] for t in trace.values())] for g in ("E","H")} for s in SIDES},
            "ordinary_EH_overlap_full_window":{s:[corr[f"ordinary_{s}_{g}"] for g in ("E","H")] for s in SIDES},
            "notch_field_error_range_each_crop_window":{d:{s:[min(t["sample"][d+"/"+s]["relative_combined"] for t in trace.values()),
                     max(t["sample"][d+"/"+s]["relative_combined"] for t in trace.values())] for s in SIDES} for d in ("dual-notch-left","bare-notch-left")}})
        full[f"{w:.12f}"]=trace
    detail=data/"upper-residual-localization-full.json";detail.write_text(json.dumps(serial(full),separators=(",",":"),allow_nan=False)+"\n")
    surface=data/"upper-residual-peak-fields.npz";np.savez_compressed(surface,**maps)
    summary={}
    for (drive,s),values in collected.items():
        # First crop is the full native aperture. Mask shares change when the outer rim is removed.
        native=[v for i,v in enumerate(values) if i%6<3]
        d={"all_window_error_range":[min(v["relative_combined"] for v in values),max(v["relative_combined"] for v in values)]}
        if drive in ("dual-notch-left","bare-notch-left"):
            d["full_aperture_residual_shares"]={g:{r:[min(v["groups"][g]["region_shares"][r] for v in native),
                max(v["groups"][g]["region_shares"][r] for v in native)] for r in NAMES} for g in ("E","H")}
            d["all_window_signed_range"]={key:[min(v[key] for v in values),max(v[key] for v in values)]
                for key in ("signed_difference","pure_residual_flux","coherent_flux")}
        summary[drive+"/"+s]=d
    row=full[f"{WAVELENGTHS[3]:.12f}"][0,2]["sample"]
    proof={"protocol_sha256":digest(PROTO),"primary_receipt_sha256":digest(receipt),"script_sha256":digest(Path(__file__)),
        "scope":"Exploratory residual, with original admission unchanged. Region shares concern squared sampled tangential E or H separately, not integrated electromagnetic energy.",
        "fractions_at_local_peak":{k:v for k,v in row.items() if "notch" in k},"all_wave_ranges":summary,
        "all_wave_correlation_and_holdout":overview,"full_diagnostics":{"path":detail.name,"sha256":digest(detail),"bytes":detail.stat().st_size},
        "peak_actual_fields":{"path":surface.name,"sha256":digest(surface),"bytes":surface.stat().st_size},
        "max_signed_closure":max(v["signed_closure"] for sub in collected.values() for v in sub),
        "all_primary_upper_both_approved":all(r["comparison"]["qualified"] for r in primary["observations"])}
    output.write_text(json.dumps(serial(proof),separators=(",",":"),allow_nan=False)+"\n")
    print("Maximum signed Poynting closure error",proof["max_signed_closure"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","prior","baseline","certificate","receipt","output"):p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args();run(a.data,a.prior,a.baseline,a.certificate,a.receipt,a.output)

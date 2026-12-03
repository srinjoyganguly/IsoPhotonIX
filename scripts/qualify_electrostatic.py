"""Reproduce the registered finite-volume and independent finite-element capacitor measurements."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from backend.electrostatic_solver import EPSILON_0_F_PER_M, solve_electrostatic

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/verification/electrostatic-protocol.json"
REGION = ("y_min_um", "y_max_um", "z_min_um", "z_max_um", "epsilon_r")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(protocol, name, ny, nz):
    case = protocol["cases"][name]
    return {
        "ny": ny, "nz": nz, "width_um": protocol["dimensions_um"]["width"],
        "height_um": protocol["dimensions_um"]["height"], "bottom_V": protocol["potentials_V"]["bottom"],
        "top_V": protocol["potentials_V"]["top"], "background_epsilon_r": case["background"],
        "rectangles": [dict(zip(REGION, rec, strict=True)) for rec in case["rectangles"]],
    }


def retain(folder, name, arrays):
    target = folder / (name+".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if set(arrays) != set(saved.files) or any(not np.array_equal(v,saved[k]) for k,v in arrays.items()):
                raise ValueError("A different raw acquisition already exists: "+str(target))
    else:
        np.savez_compressed(target, **arrays)
    return {
        "local_path": str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target),
        "bytes": target.stat().st_size, "sha256": digest(target),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k,v in arrays.items()},
    }


def analytic_case(name, cfg, arrays, summary):
    w,h = cfg["width_um"],cfg["height_um"]
    delta = cfg["top_V"]-cfg["bottom_V"]
    z = arrays["z_um"][:,None]
    if name=="series":
        inv = .8/8+(h-.8)/2
        cap = EPSILON_0_F_PER_M*w/inv
        v = cfg["bottom_V"]+delta*(np.minimum(z,.8)/8+np.maximum(z-.8,0)/2)/inv
        e = -delta/np.where(z<.8,8.,2.)/inv*1e6
        displacement = -EPSILON_0_F_PER_M*delta/inv*1e6
    else:
        eps = np.ones_like(arrays["y_um"]) if name=="vacuum_uniform" else np.where(
            (arrays["y_um"]> -1.6)&(arrays["y_um"]< -.4),8.,2.)
        cap = EPSILON_0_F_PER_M*(w/h if name=="vacuum_uniform" else (1.2*8+(w-1.2)*2)/h)
        v = cfg["bottom_V"]+delta*z/h
        e = -delta/h*1e6
        displacement = EPSILON_0_F_PER_M*eps*e
    scale = abs(delta)/h*1e6
    return {
        "reference_capacitance_F_per_m": cap,
        "C_relative": abs(summary["capacitance_F_per_m"]/cap-1),
        "energy_C_relative": abs(summary["capacitance_energy_F_per_m"]/cap-1),
        "Vlinf_over_bias": np.max(abs(arrays["potential_V"]-v))/abs(delta),
        "Elinf_over_bias_per_height": max(np.max(abs(arrays["Ey_V_per_m"])),np.max(abs(arrays["Ez_V_per_m"]-e)))/scale,
        "Dfaces_linf_relative": max(np.max(abs(arrays["Dy_faces_C_per_m2"])),np.max(abs(arrays["Dz_faces_C_per_m2"]-displacement)))/np.max(abs(displacement)),
    }


def finite_elements(cfg, diagonal, fixed_probes=()):
    """Independent nodal variational assembly on a conforming triangular mesh."""
    start=perf_counter()
    ny,nz=cfg["ny"],cfg["nz"]
    grid_y=np.linspace(-cfg["width_um"]/2,cfg["width_um"]/2,ny+1)
    grid_z=np.linspace(0,cfg["height_um"],nz+1)
    gy,gz=np.meshgrid(grid_y,grid_z)
    if diagonal=="oblique":
        iy,iz=np.meshgrid(np.arange(ny+1),np.arange(nz+1))
        y_step=cfg["width_um"]/ny
        z_step=cfg["height_um"]/nz
        move_y=.18*y_step*np.sin(.81*iy+.93*iz)
        move_z=.18*z_step*np.sin(1.13*iy-.77*iz)
        edge=(iy==0)|(iy==ny)|(iz==0)|(iz==nz)
        move_y[edge]=0;move_z[edge]=0
        for region in cfg["rectangles"]:
            for face in ("y_min_um","y_max_um"):
                move_y[np.isclose(gy,region[face],atol=1e-12,rtol=0)]=0
            for face in ("z_min_um","z_max_um"):
                move_z[np.isclose(gz,region[face],atol=1e-12,rtol=0)]=0
        for y,z in fixed_probes:
            pin=(abs(gy-y)<1e-12)&(abs(gz-z)<1e-12)
            if np.count_nonzero(pin)!=1:raise ValueError("A field probe is not on the mesh.")
            move_y[pin]=0;move_z[pin]=0
        gy+=move_y;gz+=move_z
    coordinates=np.column_stack((gy.ravel(),gz.ravel()))
    bl=(np.arange(nz)[:,None]*(ny+1)+np.arange(ny)).ravel()
    br,tl,tr=bl+1,bl+ny+1,bl+ny+2
    if diagonal=="rising":
        pairs=((bl,br,tr),(bl,tr,tl))
    else:
        pairs=((bl,br,tl),(br,tr,tl))
    cells=np.vstack([np.column_stack(tri) for tri in pairs])
    p=coordinates[cells]
    area2=(p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])-(p[:,2,0]-p[:,0,0])*(p[:,1,1]-p[:,0,1])
    if np.any(area2<=0):
        raise ValueError("Triangle orientation is inconsistent.")
    centroid=p.mean(axis=1)
    corner_dot=[np.sum((p[:,(i+1)%3]-p[:,i])*(p[:,(i-1)%3]-p[:,i]),axis=1) for i in range(3)]
    nonright=float(np.mean(np.min(np.abs(corner_dot),axis=0)>1e-6*area2))
    if diagonal=="oblique" and nonright<.1:raise ValueError("The nonorthogonal control has too few oblique elements.")
    eps=np.full(len(cells),cfg["background_epsilon_r"],dtype=float)
    for r in cfg["rectangles"]:
        inside=(centroid[:,0]>r["y_min_um"])&(centroid[:,0]<r["y_max_um"])&(centroid[:,1]>r["z_min_um"])&(centroid[:,1]<r["z_max_um"])
        vertices=p[inside]
        if (vertices[:,:,0].min()<r["y_min_um"]-1e-12 or vertices[:,:,0].max()>r["y_max_um"]+1e-12
                or vertices[:,:,1].min()<r["z_min_um"]-1e-12 or vertices[:,:,1].max()>r["z_max_um"]+1e-12):
            raise ValueError("Finite element crosses the dielectric interface.")
        expected=(r["y_max_um"]-r["y_min_um"])*(r["z_max_um"]-r["z_min_um"])
        if abs(np.sum(area2[inside])/2-expected)>1e-12:raise ValueError("Triangular dielectric area differs from the design.")
        eps[inside]=r["epsilon_r"]
    delta=np.roll(p,-1,axis=1)-np.roll(p,1,axis=1)
    grad=np.stack((delta[:,:,1],-delta[:,:,0]),axis=2)/area2[:,None,None]
    local=(eps*area2/2)[:,None,None]*np.einsum("tiv,tjv->tij",grad,grad)
    n=len(coordinates)
    rows=np.broadcast_to(cells[:,:,None],local.shape).ravel()
    cols=np.broadcast_to(cells[:,None,:],local.shape).ravel()
    K=coo_matrix((local.ravel(),(rows,cols)),shape=(n,n)).tocsc()
    top=coordinates[:,1]==cfg["height_um"]
    bottom=coordinates[:,1]==0
    free=np.flatnonzero(~(top|bottom))
    v=np.zeros(n);v[top]=cfg["top_V"];v[bottom]=cfg["bottom_V"]
    v[free]=spsolve(K[free,:][:,free],-(K@v)[free],permc_spec="MMD_AT_PLUS_A",use_umfpack=False)
    charges=EPSILON_0_F_PER_M*(K@v)
    bias=cfg["top_V"]-cfg["bottom_V"]
    e=-np.einsum("tiv,ti->tv",grad,v[cells])
    energy=EPSILON_0_F_PER_M*.5*np.sum((eps*area2/2)*np.sum(e**2,axis=1))
    node_field=np.zeros((n,2));weight=np.zeros(n)
    for i in range(3):
        np.add.at(node_field,cells[:,i],area2[:,None]*e)
        np.add.at(weight,cells[:,i],area2)
    node_field=node_field/weight[:,None]*1e6
    summary={
        "fraction_nonright_triangles":nonright, "minimum_signed_triangle_area_um2":float(min(area2)/2),
        "elements": len(cells), "nodes": n, "C_reaction_F_per_m": float(charges[top].sum()/bias),
        "C_energy_F_per_m": float(2*energy/bias**2), "top_charge_C_per_m": float(charges[top].sum()),
        "bottom_charge_C_per_m": float(charges[bottom].sum()), "energy_J_per_m": float(energy),
        "free_node_residual_C_per_m": float(np.max(abs(charges[free]))), "wall_seconds": perf_counter()-start,
    }
    arrays={"y_um":grid_y,"z_um":grid_z,"potential_V":v.reshape(gz.shape),
        "Ey_V_per_m":node_field[:,0].reshape(gz.shape),"Ez_V_per_m":node_field[:,1].reshape(gz.shape)}
    if diagonal=="oblique":
        arrays.update(node_y_um=gy,node_z_um=gz)
    return summary,arrays


def sample(arrays,name,points):
    if "node_y_um" in arrays:
        values=[]
        for y,z in points:
            inside=(abs(arrays["node_y_um"]-y)<1e-12)&(abs(arrays["node_z_um"]-z)<1e-12)
            if np.count_nonzero(inside)!=1:raise ValueError("Could not recover a unique fixed unstructured probe.")
            values.append(arrays[name][inside].item())
        return np.asarray(values)
    data=RegularGridInterpolator((arrays["z_um"],arrays["y_um"]),arrays[name],bounds_error=True)
    return data(np.asarray(points)[:,::-1])


def invalid_controls(config):
    changed={}
    bad=copy.deepcopy(config);bad["top_V"]=bad["bottom_V"];changed["zero_bias"]=bad
    bad=copy.deepcopy(config);bad["rectangles"][0]["z_max_um"]+=.01;changed["misaligned_rectangle"]=bad
    bad=copy.deepcopy(config);bad["rectangles"][0]["epsilon_r"]=-2;changed["negative_permittivity"]=bad
    bad=copy.deepcopy(config);bad["rectangles"].append(dict(bad["rectangles"][0]));changed["overlap"]=bad
    bad=copy.deepcopy(config);bad["rectangles"][0]["z_min_um"]=.1;changed["single_cell_background_gap"]=bad
    bad=copy.deepcopy(config);bad["rectangles"][0]["z_max_um"]=.1;changed["single_cell_rectangle"]=bad
    found={}
    for name,cfg in changed.items():
        try:
            solve_electrostatic(cfg)
        except ValueError as err:
            found[name]=str(err)
        else:
            raise ValueError("Invalid configuration was accepted: "+name)
    return found


def run(data,output):
    data.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(PROTOCOL.read_bytes())
    cases={};native={};gates={};tol=protocol["gates"]
    for ny,nz in protocol["grid_cells_yz"]:
        for name in protocol["cases"]:
            key=f"{name}-{ny}x{nz}"
            cfg=setup(protocol,name,ny,nz);s,a=solve_electrostatic(cfg)
            cases[key]={"config":cfg,"summary":s,"raw":retain(data,key,a)}
            if name=="fringing":
                native[ny]=(cfg,s,a)
            else:
                c=analytic_case(name,cfg,a,s);cases[key]["analytic"]=c
                gates[key+"_analytical_fields_and_C"]=bool(max(v for k,v in c.items() if k!="reference_capacitance_F_per_m")<=1e-9)
            gates[key+"_charge_energy_Gauss"]=bool(
                s["capacitance_difference_relative"]<=tol["C_charge_vs_energy_relative_max"]
                and s["charge_imbalance_relative"]<=tol["relative_terminal_charge_imbalance_max"]
                and s["gauss_residual_relative"]<=tol["max_dimensionless_volume_flux_residual"])
    cfg,s,b=native[80];bias=cfg["top_V"]-cfg["bottom_V"]
    e_scale=abs(bias)/cfg["height_um"]*1e6
    invariance={}
    for kind in ("swap","offset"):
        c=cfg.copy();sgn=-1 if kind=="swap" else 1
        if kind=="swap":
            c["bottom_V"],c["top_V"]=cfg["top_V"],cfg["bottom_V"]
            expected=cfg["top_V"]+cfg["bottom_V"]-b["potential_V"]
        else:
            c["bottom_V"]+=17.25;c["top_V"]+=17.25
            expected=b["potential_V"]+17.25
        ss,aa=solve_electrostatic(c)
        key="fringing-"+kind;cases[key]={"config":c,"summary":ss,"raw":retain(data,key,aa)}
        residuals={k:abs(ss[k]/s[k]-1) for k in ("capacitance_F_per_m","capacitance_energy_F_per_m","energy_J_per_m")}
        residuals.update({k:abs(ss[k]/s[k]-sgn) for k in ("bottom_charge_C_per_m","top_charge_C_per_m")})
        residuals["potential_V"]=np.max(abs(aa["potential_V"]-expected))/abs(bias)
        for k in ("Ey_V_per_m","Ez_V_per_m","Dy_faces_C_per_m2","Dz_faces_C_per_m2"):
            residuals[k]=np.max(abs(aa[k]-sgn*b[k]))/np.max(abs(b[k]))
        invariance[kind]=residuals
        gates[key]=bool(max(residuals.values())<=tol["terminal_bias_swap_and_offset_normalized_max"])
    fem={};references={}
    for diagonal in ("rising","falling"):
        cfgfe=setup(protocol,"fringing",160,80)
        ss,aa=finite_elements(cfgfe,diagonal);references[diagonal]=(ss,aa)
        fem[diagonal]={"summary":ss,"raw":retain(data,"triangles-"+diagonal,aa)}
        gates["FE_"+diagonal+"_reaction_energy"]=bool(abs(ss["C_reaction_F_per_m"]/ss["C_energy_F_per_m"]-1)<1e-9)
    cap0=references["rising"][0]["C_reaction_F_per_m"]
    fe_flip=abs(references["falling"][0]["C_reaction_F_per_m"]/cap0-1)
    mesh_change=abs(native[40][1]["capacitance_F_per_m"]/s["capacitance_F_per_m"]-1)
    gates["independent_FE_diagonal_flip"]=bool(fe_flip<=tol["fringing_two_FE_orientations_relative_C_max"])
    gates["finite_volume_mesh_change"]=bool(mesh_change<=tol["fringing_FV_finer_to_coarser_C_relative_max"])
    comparisons={}
    for nr,(cfg,s,a) in native.items():
        for direction,(ss,aa) in references.items():
            cp=abs(s["capacitance_F_per_m"]/ss["C_reaction_F_per_m"]-1)
            component={}
            for prop in ("potential_V","Ey_V_per_m","Ez_V_per_m"):
                pts=protocol["potential_points_yz_um" if prop=="potential_V" else "field_points_yz_um"]
                left,right=sample(a,prop,pts),sample(aa,prop,pts)
                scale=abs(bias) if prop=="potential_V" else e_scale
                component[prop]={"FV":left.tolist(),"FE":right.tolist(),"max_normalized_difference":float(np.max(abs(left-right))/scale)}
            key=f"FV{nr}-FE-{direction}"
            comparisons[key]={"C_relative_difference":cp,"field_comparisons":component}
            gates[key]=bool(cp<=tol[f"fringing_FV{cfg['nz']}_vs_FE_relative_C_max"]
                and component["potential_V"]["max_normalized_difference"]<=tol["point_potential_FV_vs_FE_abs_over_bias_max"]
                and max(component[k]["max_normalized_difference"] for k in ("Ey_V_per_m","Ez_V_per_m"))<=tol["sample_fringe_fields_abs_over_V_per_height_max"])
    supplemental=ROOT/"docs/verification/electrostatic-oblique-protocol.json"
    extra=json.loads(supplemental.read_bytes())["gates"]
    oblique={}
    for size in (80,160):
        name=f"oblique-{size}x{size//2}"
        ss,aa=finite_elements(setup(protocol,"fringing",size,size//2),"oblique",
                              protocol["field_points_yz_um"]+protocol["potential_points_yz_um"])
        entry={"raw":retain(data,name,aa),"summary":ss}
        oblique[name]=entry
        gates[name+"_reaction_energy"]=bool(abs(ss["C_reaction_F_per_m"]/ss["C_energy_F_per_m"]-1)<extra["new_mesh_reaction_vs_gradient_energy_relative_max"])
        if size==160:
            cap=ss["C_reaction_F_per_m"]
            entry["relative_capacitance_residuals"]={
                "versus_right_FE_fine":abs(cap/cap0-1),
                "versus_oblique_FE_coarse":abs(oblique["oblique-80x40"]["summary"]["C_reaction_F_per_m"]/cap-1),
                "versus_FV_fine":abs(native[80][1]["capacitance_F_per_m"]/cap-1)}
            res=entry["relative_capacitance_residuals"]
            gates["fine_oblique_C_crosschecks"]=bool(res["versus_right_FE_fine"]<=extra["fine_structured_vs_new_capacitance_relative_max"]
                and res["versus_oblique_FE_coarse"]<=extra["two_oblique_FE_capacitance_relative_max"]
                and res["versus_FV_fine"]<=extra["original_finer_FV_vs_oblique_fine_C_relative_max"])
            for prop in ("potential_V","Ey_V_per_m","Ez_V_per_m"):
                pts=protocol["potential_points_yz_um" if prop=="potential_V" else "field_points_yz_um"]
                scale=abs(bias) if prop=="potential_V" else e_scale
                left,right=sample(native[80][2],prop,pts),sample(aa,prop,pts)
                err=float(np.max(abs(left-right))/scale)
                entry[prop]={"fine_FV":left.tolist(),"oblique_FE":right.tolist(),"maximum_normalized_difference":err}
                lim=extra["four_point_potential_FE_vs_finer_FV_max_fraction_of_bias" if prop=="potential_V" else "two_point_directional_field_FE_vs_finer_FV_max_fraction_of_bias_per_height"]
                gates["fine_oblique_"+prop]=err<=lim
    invalid=invalid_controls(native[40][0]);gates["invalid_controls"]=len(invalid)==6
    result={
        "schema":"isophotonix-electrostatic-cross-section-qualification","schema_version":1,
        "protocol_sha256":digest(PROTOCOL),"source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),ROOT/"backend/electrostatic_solver.py")},
        "native_target":"CPU","python":platform.python_version(),"architecture":platform.machine(),
        "threads":{"OMP_NUM_THREADS":os.environ.get("OMP_NUM_THREADS"),"OPENBLAS_NUM_THREADS":os.environ.get("OPENBLAS_NUM_THREADS")},
        "supplemental_oblique_protocol_sha256":digest(supplemental),"supplemental_oblique_FEM":oblique,
        "native_finite_volume":cases,"independent_triangle_FEM":fem,"matched_fringe_comparisons":comparisons,
        "bias_invariance_normalized_errors":invariance,"restored_conditioning_rejections":invalid,
        "fringe_FE_diagonal_capacitance_relative_change":fe_flip,"fringe_FV_mesh_capacitance_relative_change":mesh_change,
        "qualified":all(gates.values()),"gates":gates,
        "scope":"Static 2D invariant scalar dielectric with full-width perfect electrodes and sidewall insulation. Fringing is evaluated inside the model between dielectric boundaries. Exterior electrode fringe and signed optical coupling are outside this study.",
    }
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"{sum(gates.values())}/{len(gates)} registered gates pass. Failed: {[k for k,v in gates.items() if not v]}")
    if not all(gates.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();run(args.data.resolve(),args.output)

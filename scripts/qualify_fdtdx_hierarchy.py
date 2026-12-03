"""Acquire FDTDX modes and a four-port scattering matrix for the actual packaged two-coupler mask."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FIXTURE=Path("examples/hierarchical-coupler")
PROTOCOL=Path("docs/verification/hierarchy-fdtdx-protocol.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def physical():
    data=json.loads((FIXTURE/"direct-em.json").read_bytes())
    if sha(FIXTURE/"design.gds")!=data["reference"]["mask_sha256"]:
        raise ValueError("Packaged mask bytes no longer match the independent Meep scattering reference.")
    return data


def mask_audit(root):
    import gdstk
    import klayout.db as kdb
    fixture=physical();model=fixture["study"]["model"]
    f=FIXTURE/"design.gds";layout=kdb.Layout();layout.read(str(f));top=layout.cell("NETWORK")
    layer=layout.layer(1,0);mask=kdb.Region(top.begin_shapes_rec(layer)).merged()
    if abs(layout.dbu-.001)>1e-12 or len(list(top.each_inst()))!=2:
        raise ValueError("Wrong mask database scale or child instance count.")
    geometric=kdb.Region()
    for poly in model["polygons"]:
        geometric.insert(kdb.Polygon([kdb.Point(round(x/layout.dbu),round(y/layout.dbu)) for x,y in poly]))
    library=gdstk.read_gds(f,unit=1e-6)
    independent=gdstk.boolean(library["NETWORK"].get_polygons(layer=1,datatype=0),[],"or",precision=.001)
    second=kdb.Region()
    for rail in independent:
        second.insert(kdb.Polygon([kdb.Point(round(x/.001),round(y/.001)) for x,y in rail.points]))
    xor=[(mask^q).area()*layout.dbu**2 for q in (geometric,second)]
    if len(independent)!=2 or max(xor)!=0 or abs(mask.area()*layout.dbu**2-26)>1e-10:
        raise ValueError("Independent GDS regions differ from the serialized electromagnetic model.")
    root.mkdir(parents=True,exist_ok=True)
    result=dict(mask_sha256=sha(f),fixture_sha256=sha(FIXTURE/"direct-em.json"),protocol_sha256=sha(PROTOCOL),
        area_um2=mask.area()*layout.dbu**2,independent_xor_um2=xor,cell=top.name,dbu_um=layout.dbu,
        rail_count=len(independent),child_count=len(list(top.each_inst())),ports=model["ports"],
        native_reference_sha256=fixture["reference"]["array_sha256"])
    write(root/"mask.json",result)


def port_audit(root):
    from scripts import calibrate_fdtdx_multiport as fd
    from scripts.phase_polygon_material import extruded_yee
    from backend.adapters.fdtdx_ports3d_adapter import modal_amplitudes,port_basis
    data=physical();model=data["study"]["model"]
    mask=json.loads((root/"mask.json").read_bytes())
    if mask["mask_sha256"]!=sha(FIXTURE/"design.gds") or mask["fixture_sha256"]!=sha(FIXTURE/"direct-em.json"):
        raise ValueError("Preflight GDS binding changed.")
    jax,jnp,_,target=fd._ports_runtime("cpu")
    res=16;shape,pml,axes,ports=fd.grid(model,res);dx=1/res
    tensor=extruded_yee(model,res,axes,model["polygons"])
    rows=[];basis_by_hash={}
    freq=np.array(model["frequency_per_um"]);dt=.99*dx*1e-6/299792458/np.sqrt(3)
    for i,p in enumerate(ports):
        if abs(p['actual_x']-p['x'])>1e-12 or abs(p['actual_y']-p['y'])>1e-12:
            raise ValueError("FDTDX and the mask use different physical port faces.")
        ix,y,z=p['start'];_,sy,sz=p['shape']
        ref=extruded_yee(model,res,axes,[fd.straight_polygon(model,i)])
        local=tensor[:,ix:ix+1,y:y+sy,z:z+sz];source=tensor[:,p['source_ix']:p['source_ix']+1,y:y+sy,z:z+sz]
        diffs=[float(np.max(abs(local-ref[:,ix:ix+1,y:y+sy,z:z+sz]))),
               float(np.max(abs(source-ref[:,p['source_ix']:p['source_ix']+1,y:y+sy,z:z+sz])))]
        if max(diffs)>1e-6:raise ValueError(f"Physical terminal or source material differs for {p['name']}: {diffs}")
        signature=fd.digest(local)
        if signature not in basis_by_hash:
            b,info=port_basis(jax.device_put(1/local,target),freq,freq*299792458e6,dx,dt,model['cladding_index'],model['core_index'])
            e,h=b['mode_e'],b['mode_h'];amplitude,energy=modal_amplitudes(np.concatenate([e,h],axis=1),e,h,dx**2)
            reverse,_=modal_amplitudes(np.concatenate([e,-h],axis=1),e,h,dx**2)
            errors=[float(np.max(abs(amplitude[:,1]))),float(np.max(abs(reverse[:,0]))),
                    float(np.max(abs(amplitude[:,0]/np.sqrt(energy)-1))),float(np.max(abs(reverse[:,1]/np.sqrt(energy)-1)))]
            if max(errors)>1e-5 or min(energy)<=0:raise ValueError(f"Native bidirectional port calibration failed: {errors}")
            basis_by_hash[signature]=dict(basis=info,normalization_errors=errors,native_mode_EH_sha256=fd.digest(np.stack([e,h])),
                                         mode_power=energy.tolist())
        rows.append(dict(name=p['name'],positions=[p['x'],p['y'],p['source_x']],lattice_start=p['start'],
                         tensor_sha256=signature,source_tensor_sha256=fd.digest(source),reference_errors=diffs,
                         **basis_by_hash[signature]))
    write(root/"cpu-modes.json",dict(mask_sha256=mask['mask_sha256'],grid=shape,pml_cells=pml,full_tensor_sha256=fd.digest(tensor),
        port_order=[p['name'] for p in ports],frequencies_per_um=freq.tolist(),ports=rows,
        device=str(target),runtime_versions=fd.build_plan(model,'cpu',16,300,target,'polygon-area')['versions']))


def short_control(root):
    from scripts import calibrate_fdtdx_multiport as fd
    model=dict(physical()['study']['model'])
    # Translate one homogeneous lead to the cell center and retain its silicon,
    # actual transverse source/monitor aperture, pulse, wavelength bins and PML.
    model.update(cell=[4.5,4.,4.],straight_extent=3.,case="hierarchy-lead-cpu")
    model["ports"]=[dict(name="lead",x=-.5,y=0.,source_x=-1.0,inward_sign=1)]
    model["polygons"]=[fd.straight_polygon(model,0)]
    runtime=fd._ports_runtime('cpu')
    path=root/"cpu-through.npz"
    amps,details=fd.stage(runtime,model,16,80.,0,True,path,{},'polygon-area')
    t=amps[1,:,0]/amps[0,:,0];back=amps[0,:,1]/amps[0,:,0]
    power_error=float(np.max(abs(abs(t)**2-1)))
    write(root/"cpu-through.json",dict(archive_sha256=sha(path),mask_sha256=sha(FIXTURE/'design.gds'),
        study="translated 1 um straight through calibration",model=model,details=details,through_complex=fd.complex_components(t),
        back_complex=fd.complex_components(back),power_error=power_error,passed=bool(power_error<=.03 and details["settled"])))
    if power_error>.03 or not details["settled"]:
        raise ValueError("Native CPU lead calibration did not meet the registered through/settling controls.")


def gpu(root):
    from scripts import calibrate_fdtdx_multiport as fd
    study=physical()['study'];model=study['model'];mask=json.loads((root/"mask.json").read_bytes());ports=json.loads((root/"cpu-modes.json").read_bytes())
    cpu=json.loads((root/"cpu-through.json").read_bytes())
    if not cpu['passed'] or cpu['archive_sha256']!=sha(root/'cpu-through.npz') or not(mask['mask_sha256']==ports['mask_sha256']==cpu['mask_sha256']==sha(FIXTURE/'design.gds')):
        raise ValueError("Four-port GPU acquisition requires binding to the independently validated CPU mask and lead.")
    identity = dict(mask_sha256=mask["mask_sha256"], model_fixture_sha256=sha(FIXTURE/"direct-em.json"),
        protocol_sha256=sha(PROTOCOL), geometry_audit_sha256=sha(root/"mask.json"),
        native_basis_sha256=sha(root/"cpu-modes.json"), cpu_through_sha256=sha(root/"cpu-through.json"),
        native_meep_arrays=physical()["reference"]["array_sha256"],
        exact_source_per_port=[dict(name=p["name"],tensor=p["source_tensor_sha256"],basis=p["native_mode_EH_sha256"])
                               for p in ports["ports"]])
    model=dict(model,physical_provenance=identity)
    out=root/'gpu-r16'
    return fd.run(model['case'],'gpu',16,out,after_time=study['max_after_source_time'],resume=out.exists(),
                  material_model='polygon-area',physical_model=model)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("mask","modes","cpu-through","gpu"));p.add_argument("root",type=Path)
    a=p.parse_args();{"mask":mask_audit,"modes":port_audit,"cpu-through":short_control,"gpu":gpu}[a.action](a.root)

"""Acquire the registered finer GDS hierarchy and remeasure raw directional monitor amplitudes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import calibrate_fdtdx_multiport as fd
from scripts import qualify_fdtdx_hierarchy as coarse
from scripts.phase_polygon_material import extruded_yee
from backend.adapters.fdtdx_ports3d_adapter import port_basis

PROTOCOL = Path("docs/verification/hierarchy-fdtdx-refinement-protocol.json")


def load(path):
    return json.loads(path.read_bytes())


def aperture(tensor, port, plane):
    ix, y, z = port["start"]
    _, ny, nz = port["shape"]
    x = ix if plane == "monitor" else port["source_ix"]
    return tensor[:, x:x+1, y:y+ny, z:z+nz]


def bases(resolution, runtime=None):
    """Solve physical modes anew on a native CPU at every distinct straight cross-section."""
    model = coarse.physical()["study"]["model"]
    jax, _, _, target = runtime or fd._ports_runtime("cpu")
    dx = 1/resolution
    box, pml, axes, ports = fd.grid(model, resolution)
    tensor = extruded_yee(model, resolution, axes, model["polygons"])
    freqs = np.asarray(model["frequency_per_um"])
    dt = .99*dx*1e-6/(299792458*np.sqrt(3))
    rows, modal, cache = [], {}, {}
    for index, port in enumerate(ports):
        if not np.allclose([port["actual_x"], port["actual_y"]], [port["x"], port["y"]], atol=1e-12,rtol=0):
            raise ValueError("A physical monitor face was displaced on this grid.")
        ref = extruded_yee(model, resolution, axes, [fd.straight_polygon(model, index)])
        local = aperture(tensor, port, "monitor")
        source = aperture(tensor, port, "source")
        for kind, values in (("monitor",local),("source",source)):
            if not np.array_equal(values, aperture(ref,port,kind)):
                raise ValueError("A straight reference differs from the physical terminal material.")
        signature = fd.digest(local)
        if signature not in cache:
            field, info = port_basis(jax.device_put(1/local,target), freqs, freqs*299792458e6, dx, dt,
                                     model["cladding_index"],model["core_index"])
            e,h = field["mode_e"],field["mode_h"]
            forward, flux = overlaps(np.concatenate([e,h],axis=1),e,h,dx)
            reverse, _ = overlaps(np.concatenate([e,-h],axis=1),e,h,dx)
            if not np.all(flux>0) or not np.allclose(forward,array_pair(np.sqrt(flux),0),atol=1e-7,rtol=1e-6) or not np.allclose(reverse,array_pair(0,np.sqrt(flux)),atol=1e-7,rtol=1e-6):
                raise ValueError("The orientation and sign of the native modal basis are unresolved.")
            cache[signature] = (e,h,info,flux)
        e,h,info,flux = cache[signature]
        modal[port["name"]] = (e,h)
        rows.append(dict(name=port["name"],source_x=port["source_x"],monitor=[port["actual_x"],port["actual_y"]],
                         source_tensor_sha256=fd.digest(source),tensor_sha256=signature,
                         native_mode_EH_sha256=fd.digest(np.stack([e,h])),mode=info,forward_flux=flux.tolist()))
    return modal,dict(mask_sha256=coarse.sha(coarse.FIXTURE/"design.gds"),full_tensor_sha256=fd.digest(tensor),
                      resolution=resolution,grid=box,pml_cells=pml,ports=rows,device=str(target))


def array_pair(a,b):
    return np.stack(np.broadcast_arrays(a,b),axis=-1)


def overlaps(fields, e, h, dx):
    """Reciprocal overlap, accumulated in complex128 using vector cross products."""
    fields=np.asarray(fields, dtype=np.complex128)
    if fields.ndim==5:
        fields=fields[:,:,0]
    def cross(a,b):
        return np.cross(np.moveaxis(a,1,-1),np.moveaxis(b,1,-1))[...,0].sum(axis=(1,2))*dx**2
    e,h=e.astype(np.complex128),h.astype(np.complex128)
    flux=cross(e,h.conj()).real/2
    electric=cross(fields[:,:3],h.conj())
    magnetic=cross(e.conj(),fields[:,3:])
    return np.stack([electric+magnetic,electric-magnetic],axis=-1)/(4*np.sqrt(flux[:,None])),flux


def cpu_controls(root):
    res=20
    mask=load(root/"mask.json")
    if mask["mask_sha256"]!=coarse.sha(coarse.FIXTURE/"design.gds") or mask["independent_xor_um2"]!=[0,0]:
        raise ValueError("The measured GDS identity or physical-area audit changed.")
    runtime=fd._ports_runtime("cpu")
    _, control=bases(res,runtime)
    coarse.write(root/"cpu-modes.json",control)
    model=dict(coarse.physical()["study"]["model"])
    model.update(cell=[4.5,4.,4.],straight_extent=3.,case="hierarchy-lead-cpu")
    model["ports"]=[dict(name="lead",x=-.5,y=0.,source_x=-1.,inward_sign=1)]
    model["polygons"]=[fd.straight_polygon(model,0)]
    output=root/"cpu-through.npz"
    amp,stage=fd.stage(runtime,model,res,80.,0,True,output,{},"polygon-area")
    transmission=amp[1,:,0]/amp[0,:,0]
    power_error=float(np.max(abs(abs(transmission)**2-1)))
    if not stage["settled"] or power_error>.03:
        raise ValueError("The finer-mesh CPU through calibration did not pass.")
    coarse.write(root/"cpu-through.json",dict(mask_sha256=control["mask_sha256"],archive_sha256=coarse.sha(output),
                 transmission=fd.complex_components(transmission),power_error=power_error,stage=stage))


def gpu(root):
    study=coarse.physical()["study"]
    modes=load(root/"cpu-modes.json")
    lead=load(root/"cpu-through.json")
    mask=load(root/"mask.json")
    if not (lead["archive_sha256"]==coarse.sha(root/"cpu-through.npz") and lead["stage"]["settled"]
            and lead["power_error"]<=.03 and modes["resolution"]==20 and "cpu" in modes["device"].lower()
            and mask["mask_sha256"]==modes["mask_sha256"]==lead["mask_sha256"]==coarse.sha(coarse.FIXTURE/"design.gds")):
        raise ValueError("The independently registered CPU gate or its native archive is missing.")
    sources=load(root/"transported-source/native-source-sha256.json")
    if any(coarse.sha(Path(path))!=digest for path,digest in sources.items()):
        raise ValueError("The frozen transported acquisition source has changed.")
    binding=dict(mask_sha256=mask["mask_sha256"],fixture_sha256=mask["fixture_sha256"],protocol_sha256=coarse.sha(PROTOCOL),
                 geometry_audit_sha256=coarse.sha(root/"mask.json"),native_basis_sha256=coarse.sha(root/"cpu-modes.json"),
                 cpu_through_sha256=coarse.sha(root/"cpu-through.json"),transported_source_sha256=sources)
    model=dict(study["model"],physical_provenance=binding)
    out=root/"gpu-r20"
    fd.run(model["case"],"gpu",20,out,after_time=study["max_after_source_time"],resume=out.exists(),
           material_model="polygon-area",physical_model=model)


def reproject(root, resolution):
    """Use the retained six-component phasors without calling the acquisition's overlap or normalization functions."""
    model=coarse.physical()["study"]["model"]
    modal,control=bases(resolution)
    names=[p["name"] for p in model["ports"]]
    signs=[p["inward_sign"] for p in model["ports"]]
    output=root/f"gpu-r{resolution}"
    checked=[]
    fresh=np.empty((3,4,4),dtype=complex)
    for inc,source in enumerate(names):
        detected={}
        for kind in ("reference","device"):
            stem=source+"-"+kind
            receipt=load(output/(stem+".json"))
            archive=output/(stem+".npz")
            if coarse.sha(archive)!=receipt["archive_sha256"]:
                raise ValueError("A native field archive changed.")
            ports=[source,"straight_through"] if kind=="reference" else names
            with np.load(archive,allow_pickle=False) as raw:
                recovered=[]
                for physical_port in ports:
                    active=source if physical_port=="straight_through" else physical_port
                    e,h=modal[active]
                    amp,_=overlaps(raw["phasors_"+physical_port],e,h,1/resolution)
                    recovered.append(amp)
                detected[kind]=np.stack(recovered)
                error=float(np.max(abs(detected[kind]-raw["amplitudes"]))/np.max(abs(raw["amplitudes"])))
            checked.append(dict(stage=stem,archive_sha256=receipt["archive_sha256"],relative_peak_error=error))
        direction=0 if signs[inc]>0 else 1
        incoming=detected["reference"][0,:,direction]
        for out,sign in enumerate(signs):
            outward=1 if sign>0 else 0
            amp=detected["device"][out,:,outward]
            if out==inc:
                amp=amp-detected["reference"][0,:,outward]
            fresh[:,out,inc]=amp/incoming
    with np.load(output/"arrays.npz",allow_pickle=False) as original:
        delta=float(np.max(abs(fresh-original["s"])))
    if max(v["relative_peak_error"] for v in checked)>2e-5 or delta>2e-5:
        raise ValueError(f"Native complex field reconstruction exceeded tolerance: {delta}.")
    measured_power=np.sum(abs(fresh)**2,axis=1)
    return dict(resolution=resolution,port_order=names,grid=control["grid"],full_tensor_sha256=control["full_tensor_sha256"],
                input_fields=checked,independent_matrix=fd.complex_components(fresh),matrix_max_abs_difference=delta,
                sum_measured_guided_power=measured_power.tolist(),
                unobserved_power_note="Signed guided coefficients cover the four fundamental modes. The residual may also include radiation, other guided modes, window error or numerical losses.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["cpu","gpu","reproject"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--resolution",type=int,choices=(16,20),default=20)
    args=parser.parse_args()
    if args.action=="reproject":
        coarse.write(args.root/f"reproject-r{args.resolution}.json",reproject(args.root,args.resolution))
    elif args.action=="gpu":
        gpu(args.root)
    else:
        cpu_controls(args.root)

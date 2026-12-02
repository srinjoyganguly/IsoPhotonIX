"""Cross-check finite-resolution phase indices with finer MPB and local Tidy3D modes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scripts.check_ring_gap_modes import boundaries
from scripts.check_straight_registration_mpb import BASE, DIMENSIONS, FIXED, MATERIALS, PORT_WAVE, VENDORS, indices, sha, slab_index, solve


def slab_mpb(mesh, side, height):
    """Read native scalar dielectric-map thickness proxy and the TE0 propagation constant."""
    import meep as mp
    from meep import mpb
    core, clad, wave = 3.48,1.44,1.55
    solver=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,side,4)),resolution=mesh,
                          default_material=mp.Medium(index=clad),tolerance=1e-10,num_bands=1,
                          deterministic=True,mesh_size=5,geometry=[mp.Block(size=mp.Vector3(mp.inf,mp.inf,height),
                                                                          material=mp.Medium(index=core))])
    k=solver.find_k(mp.NO_PARITY,1/wave,1,1,mp.Vector3(1,0,0),1e-9,2.8/wave,clad/wave,core/wave)[0]
    eps=np.asarray(solver.get_epsilon()).reshape(round(side*mesh),-1)
    layers=(eps-clad**2)/(core**2-clad**2)
    per_column=layers.sum(axis=1)/mesh
    return dict(mesh=mesh,height_um=height,lateral_span_um=side,neff=k*wave,
                analytic_neff=slab_index(height,wave,core,clad),
                scalar_dielectric_thickness_proxy_um=float(per_column.mean()),
                thickness_proxy_range_um=[float(per_column.min()),float(per_column.max())])


def mpb_study(ref):
    import meep as mp
    from meep import mpb
    mp.verbosity(0)
    output={}
    for vendor in DIMENSIONS:
        wave=PORT_WAVE if vendor=='lumerical' else 1.55
        rows=[]
        for mesh,treatment,span in ((128,FIXED,4.),(160,FIXED,4.),(192,FIXED,4.),(192,FIXED,3.),(192,MATERIALS,4.)):
            row=solve((vendor,mesh,'x',0.,wave,treatment,span,False),ref)
            rows.append(row)
            print(vendor,mesh,treatment,span,row['neff'],flush=True)
        spread=float(np.ptp([row['neff'] for row in rows[:3]]))
        domain=rows[2]['neff']-rows[3]['neff']
        output[vendor]=dict(rows=rows,last_three_index_range=spread,span4_minus3=domain,
                            qualified_fine_grid_and_span=all(r['mode_qualified'] for r in rows[:4])
                            and spread<=.001 and abs(domain)<=.0005)
    slabs=[]
    for mesh in (64,192):
        for height in (.22,20/mesh):
            for side in (1/mesh,.5):
                slabs.append(slab_mpb(mesh,side,height))
    # Nonzero in-plane and vertical cells distinguish periodic lattice from an accidental 1D solver.
    uniform=mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0,1,1)),resolution=20,
                           default_material=mp.Medium(index=1.44),num_bands=1,tolerance=1e-10,deterministic=True)
    k=uniform.find_k(mp.NO_PARITY,1/1.55,1,1,mp.Vector3(1,0,0),1e-9,1.4/1.55,1.2/1.55,1.8/1.55)[0]
    return dict(engine='Local MIT MPB; same numerical protocol as the original rectangle series.',
                cases=output,slabs=slabs,homogeneous_neff_analytic=1.44,homogeneous_neff_mpb=1.55*k)


def tidy_mode(vendor,mesh,span,wave,treatment,slab,ref):
    import tidy3d as td
    from tidy3d.plugins.mode import ModeSolver
    td.config.simulation.use_local_subpixel=False
    core,sub,top=indices(vendor,treatment,wave,ref)
    w,h,_=DIMENSIONS[vendor]
    width=.5 if slab else span
    y=boundaries([-width/2,width/2] if slab else [-width/2,-w/2,w/2,width/2],mesh)
    z=boundaries([-span/2,-h/2,h/2,span/2],mesh)
    grid=td.GridSpec(grid_x=td.UniformGrid(dl=1/mesh),grid_y=td.CustomGridBoundaries(coords=y),
                     grid_z=td.CustomGridBoundaries(coords=z))
    objects=[]
    if sub!=top:
        objects.append(td.Structure(geometry=td.Box.from_bounds((-td.inf,-td.inf,-span),(td.inf,td.inf,-h/2)),
                                    medium=td.Medium(permittivity=sub**2)))
    objects.append(td.Structure(geometry=td.Box(size=(td.inf,td.inf if slab else w,h)),medium=td.Medium(permittivity=core**2)))
    sim=td.Simulation(size=(.2,width,span),structures=objects,medium=td.Medium(permittivity=top**2),grid_spec=grid,
                      run_time=1e-12,boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    # With no lateral PML, the 1D TE slab is uniform horizontally; the default PEC modal boundary
    # permits the Ey-polarized branch normal to the lateral faces.
    pml=round(.25*mesh)
    spec=td.ModeSpec(num_modes=1,target_neff=2.86 if slab else 2.05 if top==1 else 2.45,
                     precision='double',num_pml=(0 if slab else pml,pml))
    data=ModeSolver(simulation=sim,plane=td.Box(size=(0,width,span)),freqs=[td.C_0/wave],mode_spec=spec).data
    index=complex(np.asarray(data.n_complex).item())
    field=data.Ey.squeeze(drop=True).transpose('y','z')
    ys,zs=np.asarray(field.y),np.asarray(field.z)
    weight=np.abs(np.asarray(field))**2*np.gradient(ys)[:,None]*np.gradient(zs)[None,:]
    edge=abs(zs[None,:])>=.47*span
    if not slab:edge=edge | (abs(ys[:,None])>=.47*span)
    central=abs(zs[None,:])<=h/2+.15
    if not slab:central=central & (abs(ys[:,None])<=w/2+.15)
    edge_fraction=float((weight*edge).sum()/weight.sum())
    central_fraction=float((weight*central).sum()/weight.sum())
    te=float(np.asarray(data.pol_fraction.te).item())
    result=dict(vendor=vendor,mesh=mesh,slab=slab,treatment=treatment,span_um=span,wavelength_um=wave,neff=index.real,
                imaginary_neff=index.imag,quasi_te_fraction=te,central_ey_fraction=central_fraction,
                outer_ey_fraction=edge_fraction,mode_qualified=te>.8 and central_fraction>.5 and edge_fraction<.01 and max(sub,top)<index.real<core,
                grid_intervals_yz=[len(y)-1,len(z)-1])
    if slab:result['analytic_neff']=slab_index(h,wave,core,sub)
    return result


def tidy_study(ref):
    import tidy3d as td
    td.config.logging.level='ERROR'
    output={}
    for vendor in DIMENSIONS:
        wave=PORT_WAVE if vendor=='lumerical' else 1.55
        rows=[]
        for mesh,treatment,span in ((64,FIXED,2.5),(96,FIXED,2.5),(128,FIXED,2.5),(96,FIXED,3.),(128,MATERIALS,2.5)):
            row=tidy_mode(vendor,mesh,span,wave,treatment,False,ref)
            rows.append(row)
            print(vendor,mesh,treatment,span,row['neff'],flush=True)
        domain=rows[3]['neff']-rows[1]['neff']
        step=rows[2]['neff']-rows[1]['neff']
        output[vendor]=dict(rows=rows,mesh128_minus96_neff=step,span3_minus2p5=domain,
                            qualified_fine_grid_and_span=all(r['mode_qualified'] for r in rows[:4])
                            and abs(step)<=.001 and abs(domain)<=.0005)
    slabs=[tidy_mode('tidy3d',m,2.5,1.55,FIXED,True,ref) for m in (64,96,128)]
    return dict(engine='Local Tidy3D '+td.__version__+' vector double-precision modes on grids split exactly at rectangular interfaces. Each analytical section has uniform local spacing; no licensed subpixel extension. Open transverse PML for rectangles.',cases=output,
                slabs=slabs,slab_128_pass=abs(slabs[-1]['neff']-slabs[-1]['analytic_neff'])<=.002 and slabs[-1]['mode_qualified'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=('mpb','tidy3d'),required=True)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    refs=json.loads(VENDORS.read_bytes())['references']
    result=(mpb_study if args.engine=='mpb' else tidy_study)(refs)
    result.update(worker_sha256=sha(Path(__file__)),primary_worker_sha256=sha(Path(__file__).with_name('check_straight_registration_mpb.py')),
                  protocol_sha256=sha(BASE/'straight-registration-mpb-extension.json'),
                  primary_receipt_sha256=sha(BASE/'straight-registration-mpb.json'))
    with args.output.open('x') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False);stream.write('\n')

"""Independent CPU vector-mode check of guide position, mesh and material phase index.

The 3D CUDA study measures longitudinal phase. Here MPB solves for the propagation
constant at a given frequency on a transverse periodic supercell. Use the registered
Meep/MPB interpreter with one BLAS/OpenMP thread. A supplied private checkpoint
directory is reusable after interruption and contains only small numerical rows.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scripts.ring_palik_dispersion import MATERIAL_SOURCE_SHA256, WAVELENGTHS, material_samples


BASE = Path(__file__).resolve().parents[1] / 'docs/verification'
PROTOCOL = BASE / 'straight-registration-mpb-protocol.json'
VENDORS = BASE / 'isolated-ring-vendor-references.json'
PORT_WAVE = 1.5483870967741937
FIXED = 'fixed'
MATERIALS = 'published-phase'
DIMENSIONS = {'lumerical': (.4, .18, 3.1), 'tidy3d': (.43, .22, 5.)}
MPB_DOC = 'https://mpb.readthedocs.io/en/latest/Python_User_Interface/#the-inverse-problem-k-as-a-function-of-frequency'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indices(vendor, treatment, wavelength, references):
    if treatment == FIXED:
        return 3.48, 1.44, 1. if vendor == 'lumerical' else 1.44
    if treatment != MATERIALS:
        raise ValueError('Unknown dielectric treatment.')
    if vendor == 'tidy3d':
        if wavelength != 1.55:
            raise ValueError('The pinned material receipt provides phase indices at 1550 nm.')
        nk = references['tidy3d']['pinned_material_phase_control']['material_n_and_k']
        return nk['cSi'][0], nk['SiO2'][0], nk['SiO2'][0]
    samples = material_samples()
    core, oxide = (math.sqrt(np.interp(wavelength, WAVELENGTHS, samples[name])) for name in
                   ('Si (Silicon) - Palik', 'SiO2 (Glass) - Palik'))
    return core, oxide, 1.


def semicircle_phase(delta_n, wavelength_um, radius_um):
    return 2 * math.pi**2 * radius_um * delta_n / wavelength_um


def slab_index(height, wavelength, core, clad):
    """Exact TE0 even branch of a symmetric lossless slab, guided along the slab."""
    k0a = math.pi * height / wavelength
    v = k0a * math.sqrt(core**2-clad**2)
    lo, hi = 0., min(math.pi / 2, v)
    for _ in range(64):
        u = (lo + hi) / 2
        if u * math.tan(u) > math.sqrt(max(0., v*v-u*u)):
            hi = u
        else:
            lo = u
    return math.sqrt(core**2 - ((lo+hi)/(2*k0a))**2)


def settings():
    cases = []
    for vendor in DIMENSIONS:
        comparison_wave = PORT_WAVE if vendor == 'lumerical' else 1.55
        for mesh in (20,24):
            for direction in ('x','y'):
                for offset in (0., .25, .5):
                    for wave in (PORT_WAVE, 1.55):
                        cases.append((vendor,mesh,direction,offset,wave,FIXED,4.,False))
                    if vendor == 'tidy3d':
                        cases.append((vendor,mesh,direction,offset,1.55,MATERIALS,4.,False))
            if vendor == 'lumerical':
                cases.append((vendor,mesh,'x',0.,PORT_WAVE,MATERIALS,4.,False))
        for mesh in (48,64,96):
            cases.append((vendor,mesh,'x',0.,comparison_wave,FIXED,4.,False))
        for direction,offset,span in [('x',.25,4.),('x',.5,4.),('y',0.,4.),('x',0.,3.)]:
            cases.append((vendor,64,direction,offset,comparison_wave,FIXED,span,False))
        cases.append((vendor,96,'x',0.,comparison_wave,MATERIALS,4.,False))
    return [('tidy3d',m,'x',0.,1.55,FIXED,4.,True) for m in (24,64)] + cases


def solve(setting, references):
    import meep as mp
    from meep import mpb

    vendor,mesh,direction,offset,wave,treatment,span,slab = setting
    width,height,_ = DIMENSIONS[vendor]
    core,sub,top = indices(vendor,treatment,wave,references)
    # With constant lateral fields the analytic slab can use one Fourier cell
    # in the invariant horizontal direction; the vertical supercell stays physical.
    transverse_span = 1/mesh if slab else span
    axis = 0 if direction == 'x' else 1
    trans = 1-axis
    size = [0.,0.,height]
    size[axis], size[trans] = mp.inf, mp.inf if slab else width
    center = [0.,0.,0.]
    center[trans] = offset/mesh
    supercell = [0.,0.,span]
    supercell[trans] = transverse_span
    substrate_height = (span-height)/2
    objects = []
    if sub != top:
        objects.append(mp.Block(size=mp.Vector3(mp.inf,mp.inf,substrate_height),
                                center=mp.Vector3(z=-height/2-substrate_height/2),material=mp.Medium(index=sub)))
    objects.append(mp.Block(size=mp.Vector3(*size),center=mp.Vector3(*center),material=mp.Medium(index=core)))
    solver = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(*supercell)),
                            default_material=mp.Medium(index=top),resolution=mesh,geometry=objects,
                            num_bands=1,deterministic=True,tolerance=1e-10,mesh_size=5)
    kdir = mp.Vector3(x=1.) if axis == 0 else mp.Vector3(y=1.)
    freq = 1/wave
    shape = (round(transverse_span*mesh),round(span*mesh))
    field_stats = {}

    def sample(ms, band):
        field = np.asarray(ms.get_efield(band,bloch_phase=False)).reshape(*shape,3)
        power = np.abs(field)**2
        horizontal = (np.arange(shape[0])/mesh-transverse_span/2)[:,None]
        z = (np.arange(shape[1])/mesh-span/2)[None,:]
        component = power[:,:,trans]
        lateral = np.ones((shape[0],1),bool) if slab else abs(horizontal-center[trans]) <= width/2 + .15
        central = lateral & (abs(z) <= height/2 + .15)
        edge = np.broadcast_to(abs(z) >= .47*span,shape).copy()
        if not slab:
            edge |= abs(horizontal) >= .47*transverse_span
        field_stats.update(te_fraction=float(component.sum()/(component.sum()+power[:,:,2].sum())),
                           central_transverse_e_fraction=float(component[central].sum()/component.sum()),
                           outer_e_fraction=float(power[edge].sum()/power.sum()),
                           eigenfrequency_fractional_residual=float(abs(ms.freqs[band-1]/freq-1)))

    k = solver.find_k(mp.NO_PARITY,freq,1,1,kdir,1e-9,(2.3 if sub == top else 1.95)*freq,
                      max(top,sub)*freq*1.00001,core*freq,sample)[0]
    n = float(k/freq)
    passed = (max(top,sub)<n<core and field_stats['te_fraction']>.80
              and field_stats['central_transverse_e_fraction']>.50 and field_stats['outer_e_fraction']<.01
              and field_stats['eigenfrequency_fractional_residual']<1e-6)
    row = dict(vendor=vendor,mesh=mesh,axis=direction,offset_cells=offset,wavelength_um=wave,treatment=treatment,
               span_um=span,slab=slab,neff=n,core_n=core,substrate_n=sub,top_n=top,mode_qualified=passed,**field_stats)
    if slab:
        row['analytic_neff'] = slab_index(height,wave,core,sub)
        row['minus_analytic_neff'] = n-row['analytic_neff']
    return row


def summarize(rows, references):
    summary = {}
    non_slab = [r for r in rows if not r['slab']]
    for vendor,(_,_,radius) in DIMENSIONS.items():
        wave = PORT_WAVE if vendor=='lumerical' else 1.55
        selected = [r for r in non_slab if r['vendor']==vendor and r['wavelength_um']==wave]
        def match(mesh,axis='x',offset=0.,span=4.,treatment=FIXED):
            one = [r for r in selected if (r['mesh'],r['axis'],r['offset_cells'],r['span_um'],r['treatment'])==
                   (mesh,axis,offset,span,treatment)]
            if len(one)!=1: raise ValueError('Missing or repeated reference measurement.')
            return one[0]
        fine = match(96)
        mesh_delta = fine['neff']-match(64)['neff']
        span_delta = match(64)['neff']-match(64,span=3.)['neff']
        independent = match(96,treatment=MATERIALS)
        reference_rows = [fine,match(64),match(64,span=3.)]
        high_pass = all(x['mode_qualified'] for x in reference_rows) and abs(mesh_delta)<=.001 and abs(span_delta)<=.0005
        sensitivity=[]
        for mesh in (20,24,64):
            offsets = [match(mesh,offset=o) for o in (0.,.25,.5)]
            spread = float(np.ptp([r['neff'] for r in offsets]))
            phase = semicircle_phase(spread, wave, radius)
            sensitivity.append(dict(mesh=mesh,offset_range_neff=spread,offset_range_semicircle_rad=phase,
                                    all_x_offsets_qualified=all(x['mode_qualified'] for x in offsets),
                                    x_position_within_phase_budget=all(x['mode_qualified'] for x in offsets) and phase<=.10,
                                    y_minus_x_centered_neff=match(mesh,'y')['neff']-match(mesh)['neff']))
        result=dict(wavelength_um=wave,reference_neff=fine['neff'],mesh96_minus64_neff=mesh_delta,
                    span4_minus3_neff_at64=span_delta,high_mesh_and_box_gate_pass=high_pass,
                    absolute_neff_budget_from_point1rad=wave*.1/(2*math.pi**2*radius),
                    centered_material_neff_at96=independent['neff'],material_minus_fixed_at96=independent['neff']-fine['neff'],
                    position_and_axis_checks=sensitivity)
        if vendor=='lumerical':
            saved=references[vendor]['loaded_ring_ports'][0]
            assert saved['mode_wavelength_um']==wave
            result['filed_port_neff']=saved['neff']
            result['published_materials_minus_filed_port_at96']=independent['neff']-saved['neff']
        summary[vendor]=result
    return summary


def main():
    import meep as mp
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,help='Existing private directory for restartable numerical rows.')
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    mp.verbosity(0)
    reference = json.loads(VENDORS.read_bytes())['references']
    hashes = {'source':sha(Path(__file__)),'protocol':sha(PROTOCOL),'references':sha(VENDORS),
              'filed_material':MATERIAL_SOURCE_SHA256}
    rows=[]
    for setting in settings():
        identity = hashlib.sha256(json.dumps([hashes,setting],sort_keys=True).encode()).hexdigest()
        cached = args.checkpoint / (identity+'.json') if args.checkpoint else None
        if cached and cached.is_file():
            row = json.loads(cached.read_text())
        else:
            row = solve(setting,reference)
            if cached:
                with cached.open('x') as stream: json.dump(row,stream,allow_nan=False)
        rows.append(row)
        print(len(rows),setting,round(row['neff'],8),row['mode_qualified'],flush=True)
    metadata = list((Path(sys.prefix)/'conda-meta').glob('mpb-*.json'))
    if len(metadata)!=1: raise ValueError('Expected one registered MPB source record.')
    package = json.loads(metadata[0].read_bytes())
    result=dict(schema=1,method='CPU MPB longitudinal Bloch-vector root at the specified frequency, fundamental full-vector guided mode, periodic transverse supercell, 5-point material smoothing window; dimensions in micrometres.',
                meep=mp.__version__,mpb=package['version'],mpb_build=package['build'],numpy=np.__version__,
                source_sha256=hashes,upstream=MPB_DOC,field_qualification='Intensity ratios refer to unweighted electric components sampled on the native MPB grid.',
                limitations='Both Cartesian lattices represent the same physical guide. MPB is a reciprocal-space transverse eigenproblem. The FDTD phase includes its temporal and longitudinal spatial discretization. A material phase-index substitution at one frequency omits temporal loss and dispersion in the wave propagation. The finest reference remains a finite periodic-supercell calculation.',
                comparison_materials=dict(lumerical='Linear interpolation in the filed real permittivity samples at the exact saved port wavelength.',
                                          tidy3d='Pinned notebook cSi and SiO2 Palik_Lossless, real phase indices from local Tidy3D 2.11.2 at 1550 nm; both tiny extinction terms excluded.'),
                summary=summarize(rows,reference),slab_fine_gate=all(abs(r['minus_analytic_neff'])<=.002 and r['mode_qualified']
                    for r in rows if r['slab'] and r['mesh']==64),rows=rows)
    with args.output.open('x') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

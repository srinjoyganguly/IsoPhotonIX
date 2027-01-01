"""Audit the native current's spatial support, independently of any 3D field or material fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import meep as mp
import numpy as np

if __package__:
    from .check_benchmark_manifest import packed_result
else:
    from check_benchmark_manifest import packed_result

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT/'docs/verification/fdtdx-lorentz-meep-source-support-protocol.json'
DIGEST = '6f658d01fd06e215bf4cfe007b45af14cfbe7a058bec4c9548570196e9a1c5ea'


def current_support(mesh, cells, position):
    cell = mp.Vector3(*(n/mesh for n in cells))
    source = mp.Source(mp.ContinuousSource(frequency=1/1.55),component=mp.Ey,center=mp.Vector3(*position))
    sim = mp.Simulation(cell_size=cell,resolution=mesh,sources=[source],boundary_layers=[mp.PML(.5)])
    try:
        sim.init_sim()
        gv = sim.fields.gv
        native_ey = gv.loc(mp.Ey,0)
        centered = gv.loc(mp.Dielectric,0)
        shifts = np.array([native_ey.in_direction(d)-centered.in_direction(d) for d in (mp.X,mp.Y,mp.Z)])
        volume = mp.Volume(center=mp.Vector3(*position),size=mp.Vector3(*(8/mesh for _ in range(3))))
        current = sim.get_source(component=mp.Ey,vol=volume)
        axes = sim.get_array_metadata(vol=volume)[:3]
        if current.shape != tuple(map(len,axes)):
            raise ValueError('Native source slice axes and field amplitudes disagree.')
        cutoff = 1e-10*np.max(np.abs(current))
        indices = np.argwhere(np.abs(current)>cutoff)
        values = current[tuple(indices.T)]
        if np.max(np.abs(values.imag))>1e-12 or np.min(values.real)<=0:
            raise ValueError('Expected a positive real point-source spatial distribution.')
        locations = np.array([[axis[idx] for axis,idx in zip(axes,index)] for index in indices])+shifts
        weights = values.real/sum(values.real)
        centroid = np.sum(locations*weights[:,None],axis=0)
        rms = np.sqrt(np.sum(weights[:,None]*(locations-centroid)**2,axis=0))
        return {'grid_xyz':cells,'requested_native_um':position,'dielectric_to_ey_shift_um':shifts.tolist(),
                'nonzero_sites':len(weights),'normalized_weights':weights.tolist(),'native_sites_um':locations.tolist(),
                'weighted_centroid_um':centroid.tolist(),'rms_support_um':rms.tolist(),
                'centroid_error_um':float(np.max(abs(centroid-position))),'dominant_fraction':float(max(weights)),
                'native_centroid_agreement':bool(np.max(abs(centroid-position))<=1e-9),
                'single_site':bool(max(weights)>=.999999)}
    finally:
        sim.reset_meep()


def main(output):
    if hashlib.sha256(REGISTRATION.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Native source-support preregistration changed.')
    base=packed_result('fdtdx-lorentz-native-source-cpu')
    refinement=json.loads((ROOT/'docs/verification/fdtdx-lorentz-phase-refinement.json').read_bytes())
    source_design=json.loads((ROOT/'docs/verification/fdtdx-lorentz-source-location-protocol.json').read_bytes())['design']
    points={}
    for mesh in (16,24):
        found=base['cases'][f'meep-cpu-r{mesh}-90fs-full']
        points[mesh,'original']=(found['grid_xyz'],[found['source_um'][a] for a in 'xyz'])
    points[28,'original']=(refinement['raw']['meep-r28-90fs-full']['grid_xyz'],source_design['original_applied_um']['28'])
    points[20,'original']=(source_design['resources']['20']['grid'],source_design['original_applied_um']['20'])
    for mesh in (20,28):
        points[mesh,'common']=(source_design['resources'][str(mesh)]['grid'],source_design['common_requested_and_applied_source_um'])
    rows={f'r{mesh}-{source}':current_support(mesh,*case) for (mesh,source),case in points.items()}
    doc={'schema':'isophotonix-native-meep-lorentz-current-support','version':1,'preregistration_sha256':DIGEST,
         'meep_version':mp.__version__,'cases':rows,
         'checked_native_centroids':all(row['native_centroid_agreement'] for row in rows.values()),
         'all_single_site':all(row['single_site'] for row in rows.values())}
    with output.open('x') as stream:
        json.dump(doc,stream,indent=2,allow_nan=False);stream.write('\n')
    print({key:(value['nonzero_sites'],value['dominant_fraction'],value['centroid_error_um']) for key,value in rows.items()})


if __name__ == '__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output',type=Path,required=True)
    mp.verbosity(0)
    main(args.parse_args().output)

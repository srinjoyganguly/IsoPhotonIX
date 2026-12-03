"""Independently examine both launch neighborhoods of each native upper-ring intervention."""
import argparse
import json
from pathlib import Path
import numpy as np

from scripts.calibrate_loaded_ring3d import fingerprint
from scripts.loaded_ring_direction import configuration as original_config,material as original_material
from scripts.loaded_ring_x_registration import digest
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_upper_response import ORDER,configuration,material


def run(output):
    geometry=original_config('ring')['geometry']
    original=original_material(geometry,'coupler')
    minimum,maximum=1/geometry['silicon_index']**2,1/geometry['top_index']**2
    control_links=reciprocal_links(original,minimum,maximum)[0]
    certificate=Path('docs/verification/ring-upper-response-geometry.json')
    registered=json.loads(certificate.read_bytes())
    positions={name:configuration(case)['source_grid_start'] for name,case in [('left','bare-left'),('right','bare-right')]}
    if positions['left'][0]+positions['right'][0]!=geometry['shape'][0] or positions['left'][1:]!=positions['right'][1:]:
        raise ValueError('Source planes do not reflect symmetrically about the ring center.')
    evidence={}
    for case in ORDER:
        config=configuration(case);g=config['geometry'];tensor=material(g,'coupler')
        links=reciprocal_links(tensor,minimum,maximum)[0]
        if fingerprint(tensor)!=registered['cases'][case]['material_sha256'] or fingerprint(links)!=registered['cases'][case]['links_sha256']:
            raise ValueError('Source reciprocity control did not use the acquired physical material.')
        shape=config['ports'][0]['size'];cases={}
        for side,start in positions.items():
            ranges=tuple(slice(i-1,i+k+1) for i,k in zip(start,shape))
            if any(r.start<0 or r.stop>n for r,n in zip(ranges,g['shape'])):raise ValueError('Source halo escaped the actual grid.')
            raw=tensor[(slice(None),*ranges)];ll=links[(slice(None),*ranges)]
            if raw.tobytes()!=original[(slice(None),*ranges)].tobytes() or ll.tobytes()!=control_links[(slice(None),*ranges)].tobytes():
                raise ValueError('The intervention changed a lower-source halo.')
            inside=tuple(slice(i,i+k) for i,k in zip(start,shape))
            cases[side]=dict(start=start,size=shape,halo_cells=1,source_diagonal_sha256=fingerprint(tensor[([0,4,8],*inside)]),ranges=[[a.start,a.stop] for a in ranges],
                tensor_elements=raw.size,link_elements=ll.size,all_nine_rows_sha256=fingerprint(raw),all_four_links_sha256=fingerprint(ll))
        evidence[case]=dict(actual_drive='right' if case.endswith('right') else 'left',apertures=cases)
    left,right=positions.values()
    out=dict(certificate_sha256=digest(certificate),cases=evidence,mesh_cells_per_um=geometry['resolution'],
        source_x_um=[geometry['origin_um'][0]+p[0]/geometry['resolution'] for p in (left,right)],
        total_same_native_values=sum(v['tensor_elements']+v['link_elements'] for c in evidence.values() for v in c['apertures'].values()),
        scope='All nine native inverse dielectric rows and four reciprocal links match the original two-bus material byte for byte on both mirrored lower-launch apertures plus a full one-cell halo, including the unused opposite launch for each device. Native source waveforms and mode profiles have independent acquisition digests.')
    output.write_text(json.dumps(out,indent=2)+'\n')
    print(out['source_x_um'],out['total_same_native_values'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)

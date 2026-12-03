"""Independent CPU certificate for rigid translation, port planes and reciprocal native links."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.loaded_ring_x_registration import archive,configuration
from scripts.reciprocal_ring_wall import reciprocal_links


def source(path):
    spec=importlib.util.spec_from_file_location('registration_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def sha(a,region=slice(None)):
    h=hashlib.sha256()
    for component in a:h.update(memoryview(np.ascontiguousarray(component[region])).cast('B'))
    return h.hexdigest()


def check(mesh,cal,wall):
    cfg=configuration(mesh,'zero')['geometry'];port=[cfg['source_x']]+[p[0] for p in cfg['ports']]
    archived=archive(mesh)[0]['stages'];shape=cfg['shape'];pml=cfg['pml']
    def inverse(role,reference):
        g=configuration(mesh,role)['geometry']
        return wall.wall_inverse(g,reference,cal.disk_fractions,cal.lateral_fraction,cal.permittivity)
    baseline=inverse('bottom-reference',True);ref_hash=sha(baseline)
    assert ref_hash==archived['reference']['material_sha256']
    selected=baseline[:,port].copy()
    surfaces=[]
    for axis in range(3):
        for side in (slice(0,pml),slice(-pml,None)):
            slot=[slice(None)]*4;slot[axis+1]=side;slot=tuple(slot)
            surfaces.append((slot,baseline[slot].copy()))
    ez=baseline[8,:,:,shape[2]//2].copy();del baseline
    cases={}
    for role in ('zero','minus-half','plus-half'):
        a=inverse(role,False);total=sha(a)
        if role=='zero':assert total==archived['device']['material_sha256']
        assert np.array_equal(a[:,port],selected)
        matching=[sha(a[slot])==sha(ref) for slot,ref in surfaces]
        face_errors=[float(np.max(np.abs(a[slot]-ref))) for slot,ref in surfaces]
        assert max(face_errors)==0
        g=configuration(mesh,role)['geometry'];mid=g['shape'][2]//2
        contrast=np.abs(a[8,:,:,mid]-ez).sum(axis=1,dtype=np.float64)
        centroid=float(contrast@(np.arange(shape[0])-shape[0]/2)/contrast.sum()/mesh)
        links,diag=reciprocal_links(a,1/g['silicon_index']**2,1/min(g['top_index'],g['substrate_index'])**2)
        assert not np.any(links[:,port])
        section=slice(1,None) if role=='plus-half' else slice(None,-1)
        cases[role]=dict(material_sha256=total,shared_translated_window_material_sha256=sha(a,section),
                         reciprocal_links_sha256=sha(links),shared_translated_window_links_sha256=sha(links,section),
                         source_and_fixed_monitor_tensor_sha256=sha(a[:,port]),pml_faces_bitwise_equal_straight_reference=matching,pml_max_absolute_difference=face_errors,
                         curved_material_x_centroid_um=centroid,candidate_links=diag['active_candidate_links'],
                         links_limited=diag['links_limited'])
        del a,links
    for k in ('shared_translated_window_material_sha256','shared_translated_window_links_sha256'):
        assert cases['plus-half'][k]==cases['minus-half'][k]
    delta=cases['plus-half']['curved_material_x_centroid_um']-cases['minus-half']['curved_material_x_centroid_um']
    assert abs(delta-1/mesh)<1e-10
    # With exp(+i k x-i omega t), transfer from a fixed incident plane to the
    # displaced local interaction gains k_in delta. From that interaction to a
    # fixed output plane, signed k_out contributes -k_out delta.
    return dict(mesh=mesh,shape=shape,overlap_x_planes=shape[0]-1,centroid_displacement_um=delta,expected_one_cell_um=1/mesh,
                archived_reference_material_sha256=ref_hash,gap_nm=cfg['edge_gap_um']*1000,
                fixed_grid_indices=[int(x) for x in port],cases=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-directory',type=Path,default=ROOT/'scripts');p.add_argument('--receipt',required=True,type=Path)
    args=p.parse_args();files=[args.source_directory/n for n in ('calibrate_loaded_ring3d.py','ring_wall_tensor.py')]
    cal,wall=map(source,files)
    out=dict(schema='isophotonix-independent-ring-registration-geometry-v1',procedure='scripts/check_loaded_ring_x_registration.py',
             sources_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},rows=[check(m,cal,wall) for m in (20,24)],
             gauge='For exp(+i beta x-i omega t), translating the device by positive delta x multiplies fixed-plane S_out,in by exp(i*(beta_in-s_out*beta_out)*delta x). s_out = [-1,+1,-1,+1] for reflection, through, drop, add. Remove this phase for the +/- one-cell comparison. For unlike sampled upper/lower buses, retain their separate positive measured propagation constants.',
             scope='All nine raw Yee constitutive rows, all four assembled reciprocal links, every y/z plane within the common integer-translated x interval, full source and monitor planes, and every six-sided PML cell. The translated material and link windows are bit-identical float32. PML differences are numerically zero throughout; signs of floating zero differ from the straight reference on the two z faces. This tests only the dielectric/link geometry and analytic sign. Native source/eigenbasis identities, PML residuals, settling and spectra require separate measured controls.')
    args.receipt.write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10))
    print([(r['mesh'],r['centroid_displacement_um']) for r in out['rows']])

"""Acquire and verify the registered native CPU planar-pulse control cases and raw time windows."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.beamz_planar_solver import acquire
from backend.beamz_planar_results import read_arrays


def configuration(template,kind,mesh):
    cfg=json.loads(json.dumps(template));cfg['resolution']=mesh
    objects=cfg['geometry']['objects']
    if kind=='straight':
        cfg['geometry']['objects']=objects[:1];o=objects[0];o['position']['x']=0.;o['size']['x']=8.
        cfg['output_core_object_id']=o['id']
    else:
        gap=.125 if kind in ('small','patterned') else .375;length=4-gap/2
        for sign,o in zip((-1,1),objects):o['position']['x']=sign*(4-length/2);o['size']['x']=length
        if kind=='extended':cfg.update(source_x_um=-2.75,input_plane_x_um=-2.,output_plane_x_um=2.)
        if kind=='patterned':
            vertex=lambda x,y:dict(x=x,y=y)
            objects.append(dict(id='notch',name='Rotated notched insert',kind='polygon',visible=True,rotation_deg=12.,
                  position=dict(x=.28,y=.54,z=0.),size=dict(x=.48,y=.32,z=1.),radius=.1,inner_radius=.05,refractive_index=2.,
                  vertices=[vertex(x,y) for x,y in [(-.24,-.16),(.24,-.16),(.24,.16),(.06,.16),(.06,.04),(-.06,.04),(-.06,.16),(-.24,.16)]],holes=[]))
    return cfg


def run(template,folder,kind,r):
    cfg=configuration(template,kind,r);path=folder/((kind if kind not in ('small','extended') else kind+'-gap')+'-r'+str(r))
    if (path/'metadata.json').exists():
        m=json.loads((path/'metadata.json').read_bytes())
        if cfg!=m['config']:raise ValueError('Saved campaign input differs from the requested geometry.')
        read_arrays(path,cfg,m);return
    path.mkdir(exist_ok=True,parents=True);(path/'config.json').write_text(json.dumps(cfg,indent=2))
    m=acquire(cfg,path);m['config']=cfg;a=read_arrays(path,cfg,m)
    (path/'metadata.json').write_text(json.dumps(m,indent=2,allow_nan=False))
    print(kind,r,a['valid_bin'],a['maximum_residual'],m['timings'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=['straight','gap','extended','small','patterned'],required=True);p.add_argument('--meshes',nargs='+',type=int,default=[24,48])
    a=p.parse_args();os.environ['JAX_PLATFORMS']='cpu';template=json.loads(a.config.read_bytes())
    for mesh in a.meshes:
        for case in a.kinds:run(template,a.folder,case,mesh)

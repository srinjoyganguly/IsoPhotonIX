"""Acquire the wider-guide and weak-index fixtures with separate native CPU solvers."""
import argparse
import json
import os
from pathlib import Path

CASES={'wide-gap':(.125,None),'weak':(.5,1.98),'null':(.5,2.0)}
MESHES=(24,48)


def prepare(root):
    from backend.beamz_planar import example_planar, BeamzPlanarStudy
    for case,(length,index) in CASES.items():
        for mesh in MESHES:
            folder=root/f'{case}-r{mesh}'
            folder.mkdir(parents=True,exist_ok=True)
            config=example_planar(length,width=1.5,insert_index=index).model_dump()
            config['resolution']=mesh
            checked=BeamzPlanarStudy.model_validate(config).model_dump()
            path=folder/'config.json'
            if path.exists() and json.loads(path.read_text())!=checked:
                raise ValueError('Refusing to use a different design in this campaign directory.')
            path.write_text(json.dumps(checked,indent=2,allow_nan=False)+'\n')


def beamz(root):
    from backend.beamz_planar_solver import acquire
    from backend.beamz_planar_results import read_arrays
    if os.environ.get('JAX_PLATFORMS')!='cpu':
        raise ValueError('Explicitly set JAX_PLATFORMS=cpu for this native comparison.')
    for mesh in MESHES:
        for case in CASES:
            folder=root/f'{case}-r{mesh}'
            config=json.loads((folder/'config.json').read_text())
            path=folder/'metadata.json'
            if path.exists():
                result=json.loads(path.read_text())
                if config!=result['config']:
                    raise ValueError('Native receipt describes another configuration.')
            else:
                result=acquire(config,folder)
                result['config']=config
                read_arrays(folder,config,result)
                with path.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
            data=read_arrays(folder,config,result)
            print(case,mesh,data['valid_bin'],abs(data['reflection']),flush=True)


def meep(root):
    import meep as mp
    from scripts.measure_beamz_planar_meep import stage
    mp.verbosity(0)
    for mesh in MESHES:
        for case,(length,index) in CASES.items():
            folder=root/f'{case}-r{mesh}'
            # A fresh straight acquisition at each width, mesh and geometry provides
            # a separate null floor and launch for the independent electromagnetic code.
            for gap in (0.,length):
                record=folder/('meep-'+('gap' if gap else 'straight')+f'-r{mesh}.json')
                if record.exists():continue
                stage(mesh,gap,folder,width=1.5,fill_index=index if gap else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('prepare','beamz','meep'))
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    {'prepare':prepare,'beamz':beamz,'meep':meep}[args.operation](args.folder)

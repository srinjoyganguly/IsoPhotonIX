"""Replay an unmodified downloaded optical Python study and its notebook against the embedded native arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def replay(bundle,controller,solver):
    result={}
    with ZipFile(bundle) as z:
        cfg=json.loads(z.read('config.json'))
        assert cfg['study_type'] in ('periodic-te','periodic-tm','periodic-fdfd','strip-vector-modes','slab-modes','beamz-planar','planar-eme','waveguide-3d','layout-3d','electrostatic-capacitance','causal-film-1d')
        project=json.loads(z.read('project.json'))
        expected=json.loads(z.read('reference/metadata.json'))
        for name in z.namelist():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Expected a local project export with canonical artifact names.')
        with tempfile.TemporaryDirectory(prefix='isophotonix-periodic-replays-') as tmp:
            for route in ('python','notebook'):
                run=Path(tmp)/route
                run.mkdir()
                z.extractall(run)
                env={**os.environ,'PATH':str(controller.parent)+os.pathsep+os.environ['PATH'],
                     'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(run/'mpl'),
                     'ISOPHOTONIX_FDFD_PYTHON':str(solver),'ISOPHOTONIX_PERIODIC_CPU_PYTHON':str(solver),'FDTDX_PYTHON':str(solver),'MPB_PYTHON':str(solver),'MEEP_PYTHON':str(solver),'ISOPHOTONIX_ELECTROSTATIC_PYTHON':str(solver),'ISOPHOTONIX_EME_PYTHON':str(solver),'BEAMZ_PYTHON':str(solver)}
                env.pop('PYTHONPATH',None)
                if route=='python':
                    cmd=[str(controller),'study.py','--output','computed']
                else:
                    cmd=[str(controller),'-c','import sys;sys.path.insert(0,'+repr(str(ROOT/'scripts'))+');from verify_design_exports import execute_notebook;from pathlib import Path;execute_notebook(Path.cwd(),"study.ipynb",360)']
                status=subprocess.run(cmd,cwd=run,env=env,capture_output=True,text=True,timeout=480)
                if status.returncode:raise RuntimeError((status.stdout+status.stderr)[-2300:])
                out=run/'computed' if route=='python' else next((run/'output').iterdir())
                check=json.loads((out/'reproduction-check.json').read_bytes())
                meta=json.loads((out/'metadata.json').read_bytes())
                delta={};exact=True
                with np.load(run/'reference/arrays.npz') as old,np.load(out/'arrays.npz') as new:
                    assert set(old.files)==set(new.files)
                    for k in old.files:
                        a,b=old[k],new[k]
                        assert a.shape==b.shape and a.dtype==b.dtype and np.array_equal(np.isnan(a),np.isnan(b))
                        same=np.array_equal(a,b,equal_nan=True)
                        exact=exact and bool(same)
                        use=np.isfinite(a)
                        delta[k]=float(np.max(abs(a[use].astype(complex)-b[use]),initial=0))
                assert check['physical_results_passed'] and check['recorded_implementation_preserved'] and check['versions_match'],check
                assert meta['actual_device']==expected['actual_device'] and max(delta.values())<=1e-9
                result[route]={'all_arrays_exact':exact,'max_absolute_by_array':delta,'physical_results_passed':True,'source_preserved':True,
                    'versions_match':True,'device':meta['actual_device'],'timings':meta.get('timings',{'synchronized_solver_wall_s':meta.get('total_seconds')})}
                if route=='notebook':
                    cells=json.loads((run/'executed-study.ipynb').read_bytes())['cells']
                    images=sum('image/png' in o.get('data',{}) for c in cells for o in c.get('outputs',[]))
                    assert images>0
                    result[route].update(rendered_png_outputs=images,executed_code_cells=sum(c['cell_type']=='code' and c['execution_count'] is not None for c in cells))
    return {'schema':{'strip-vector-modes':'isophotonix-vector-strip-export-replay-v1','layout-3d':'isophotonix-layout-field-export-replay-v1','periodic-fdfd':'isophotonix-periodic-fdfd-export-replay-v1','causal-film-1d':'isophotonix-causal-film-export-replay-v1','electrostatic-capacitance':'isophotonix-electrostatic-export-replay-v1','waveguide-3d':'isophotonix-native-waveguide-export-replay-v1','planar-eme':'isophotonix-planar-eme-export-replay-v1','slab-modes':'isophotonix-slab-mode-export-replay-v1','beamz-planar':'isophotonix-beamz-planar-export-replay-v1'}.get(cfg['study_type'],'isophotonix-periodic-export-replay-v1'),'project_id':project['id'],'study_type':cfg['study_type'],'solver':cfg['solver'],
            'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),'reference_device':expected['actual_device'],'replays':result}


def compare_standalone(bundle, directory):
    """Compare the old CLI worker run with the immutable native arrays in a GUI export."""
    import io
    with ZipFile(bundle) as archive:
        source=json.loads(archive.read('config.json'))
        assert source==json.loads((directory/'config.json').read_bytes())
        assert source['study_type']=='waveguide-3d'
        with np.load(io.BytesIO(archive.read('reference/arrays.npz'))) as gui, np.load(directory/'arrays.npz') as cli:
            assert set(gui.files)==set(cli.files)
            arrays={}
            for name in gui.files:
                a,b=gui[name],cli[name]
                assert a.dtype==b.dtype and np.array_equal(a,b)
                arrays[name]={'shape':list(a.shape),'dtype':str(a.dtype),
                              'sha256':hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
        m=json.loads((directory/'metadata.json').read_bytes())
        return {'equal_native_config':True,'saved_shape_order':'z,y,x, with component leading in fields',
                'all_arrays_bitwise_equal':True,'actual_device':m['actual_device'],'timings':m['timings'],'arrays':arrays}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--notebook-python',type=Path,required=True)
    p.add_argument('--solver-python',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--native-baseline',type=Path,help='Independent native finite-waveguide CLI run directory.')
    a=p.parse_args()
    report=replay(a.bundle,a.notebook_python.absolute(),a.solver_python.absolute())
    if a.native_baseline:report['standalone_comparison']=compare_standalone(a.bundle,a.native_baseline)
    a.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10))
    print(json.dumps({k:{'exact':v['all_arrays_exact'],'max_error':max(v['max_absolute_by_array'].values())} for k,v in report['replays'].items()}))

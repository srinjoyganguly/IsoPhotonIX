"""Recompute an entire exported sweep via Python and its real Jupyter kernel, checking every native array."""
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


def check(folder, listing):
    summary=json.loads((folder/'summary.json').read_bytes())
    assert [r['coordinates'] for r in summary]==[c['coordinates'] for c in listing['cases']]
    result=[]
    for row in summary:
        assert all(row['reproduction'].values())
        case=folder/f"case-{row['index']:02d}"
        native=json.loads((case/'computed/metadata.json').read_bytes())
        physical_check=json.loads((case/'computed/reproduction-check.json').read_bytes())
        max_delta=0.; exact=True; count=0; differences={}
        for reference in sorted((case/'reference').glob('*.npz')):
            with np.load(reference) as actual,np.load(case/'computed'/reference.name) as replayed:
                assert set(actual.files)==set(replayed.files)
                for name in actual.files:
                    a,b=actual[name],replayed[name]
                    assert a.shape==b.shape and a.dtype==b.dtype and np.array_equal(np.isnan(a),np.isnan(b))
                    exact &= bool(np.array_equal(a,b,equal_nan=True))
                    use=np.isfinite(a)
                    delta=float(np.max(np.abs(a[use].astype(complex)-b[use]),initial=0))
                    max_delta=max(max_delta,delta)
                    if delta: differences[reference.name+'/'+name]=delta
                    count+=1
        assert count>0 and physical_check['physical_results_passed']
        if native['solver']=='fourier-modal': assert max_delta<=1e-9
        result.append(dict(index=row['index'],coordinates=row['coordinates'],arrays=count,bitwise_equal=exact,
                           maximum_absolute_difference=max_delta,nonidentical_arrays=differences,native_solver_seconds=native.get('total_seconds',native.get('timings',{}).get('total_s')),reproduction=row['reproduction']))
    return result


def replay(bundle,controller,solver):
    controller=str(controller.absolute());solver=str(solver.absolute())
    report={}
    with ZipFile(bundle) as archive,tempfile.TemporaryDirectory(prefix='isophotonix-sweep-replay-') as scratch:
        doc=json.loads(archive.read('sweep.json'))
        assert len(archive.namelist())==len(set(archive.namelist()))
        assert all('..' not in Path(k).parts and not Path(k).is_absolute() for k in archive.namelist())
        mappings=sum(len(c['files']) for c in doc['cases'])
        for route in ('python','notebook'):
            run=Path(scratch)/route;run.mkdir();archive.extractall(run)
            env={**os.environ,'MEEP_PYTHON':solver,'ISOPHOTONIX_PERIODIC_CPU_PYTHON':solver,'FDTDX_PYTHON':solver,'MPB_PYTHON':solver,
                 'PATH':str(Path(controller).parent)+os.pathsep+os.environ['PATH'],
                 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(run/'mpl')}
            env.pop('PYTHONPATH',None)
            if route=='python':
                cmd=[controller,'sweep.py','--output','python-output']
            else:
                cmd=[controller,'-c','import sys;sys.path.insert(0,'+repr(str(ROOT/'scripts'))+');from verify_design_exports import execute_notebook;from pathlib import Path;execute_notebook(Path.cwd(),"sweep.ipynb",2400)']
            r=subprocess.run(cmd,cwd=run,env=env,capture_output=True,text=True,timeout=7200)
            if r.returncode:raise RuntimeError((r.stdout+r.stderr)[-2200:])
            report[route]={'cases':check(run/(route+'-output'),doc)}
            if doc.get('strip_modes'):
                reference=json.loads(archive.read('recorded-strip-modes.json'))
                measured=json.loads((run/(route+'-output')/'strip-modes.json').read_bytes())
                assert measured['axes']==doc['axes']
                assert len(measured['cases'])==len(reference['cases'])
                differences={}
                for case,original in zip(measured['cases'],reference['cases'],strict=True):
                    assert case['coordinates']==original['coordinates'] and case['index']==original['index']
                    for key,value in case['mode'].items():
                        before=original['mode'][key]
                        if key in ('n_eff','mode_area_um2','edge_intensity_fraction'):
                            delta=abs(value-before)
                            assert delta<=1e-8
                            differences[key]=max(differences.get(key,0),delta)
                        else:
                            assert before==value
                old,now=reference['mesh_comparison'],measured['mesh_comparison']
                if old is None:
                    assert now is None
                else:
                    assert (old['status'],old['criteria'])==(now['status'],now['criteria'])
                    for pair,prior in zip(now['pairs'],old['pairs'],strict=True):
                        for key,value in pair.items():
                            if key in ('signed_relative_neff','signed_relative_area') and value is not None:
                                assert prior[key] is not None and abs(value-prior[key])<=1e-8
                            else:
                                assert prior[key]==value
                report[route]['strip_modes_reproduction']={'maximum_metric_differences':differences,
                    'criteria':now['criteria'] if now else None,'status':now['status'] if now else None,
                    'qualification_states':[c['mode']['qualified'] for c in measured['cases']],
                    'adjacent_pairs':now['pairs'] if now else []}
            if doc.get('basis_convergence'):
                tracked=json.loads(archive.read('recorded-basis-convergence.json'))
                checked=json.loads((run/(route+'-output')/'basis-convergence.json').read_bytes())
                assert checked['same_decision_as_recorded'] and checked['criteria']==tracked['criteria']
                assert len(checked['pairs'])==len(tracked['pairs'])
                maximum=0.
                for native,baseline in zip(checked['pairs'],tracked['pairs'],strict=True):
                    assert native['status']==baseline['status'] and native['channel_counts']==baseline['channel_counts']
                    for key in ('maximum_power_change','maximum_eligible_phase_change_rad'):
                        if baseline[key] is None:
                            assert native[key] is None
                        else:
                            maximum=max(maximum,abs(native[key]['value']-baseline[key]['value']))
                assert maximum<=1e-9
                report[route]['basis_reproduction']={'same_qualification':True,'recommended_half_orders':checked['recommended_half_orders'],
                                                    'maximum_difference_in_reported_extrema':maximum,'adjacent_pairs':len(checked['pairs'])}
            if route=='notebook':
                cells=json.loads((run/'executed-sweep.ipynb').read_bytes())['cells']
                report[route]['rendered_plots']=sum('image/png' in o.get('data',{}) for c in cells for o in c.get('outputs',[]))
    return dict(plan_sha256=doc['plan_sha256'],source_bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
                total_logical_files=mappings,unique_objects=doc['unique_files'],unique_uncompressed_bytes=doc['unique_uncompressed_bytes'],
                replays=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('bundle','controller','solver','output'):p.add_argument(field,type=Path)
    a=p.parse_args()
    result=replay(a.bundle,a.controller,a.solver)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({route:[c['bitwise_equal'] for c in values['cases']] for route,values in result['replays'].items()})

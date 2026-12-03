"""Run the independent full-device finite-height mask acquisition exported from Studio."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_bytes())


def physics_identity(doc):
    return hashlib.sha256(json.dumps(doc,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_model():
    study=read('solver-project.json')
    reference=read('native-reference.json')
    if hashlib.sha256((ROOT/'design.gds').read_bytes()).hexdigest()!=reference['mask_sha256']:
        raise ValueError('The archived mask was edited. Rebuild and check its physical polygons before solving.')
    return study,reference


def run(output, *, workers=1, launch=None, solver_python=None):
    study,reference=verify_model()
    output=Path(output)
    python=solver_python or os.environ.get('MEEP_PYTHON') or sys.executable
    environment={**os.environ,'MPLBACKEND':'Agg','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    command=[str(python),str(ROOT/'fullwave.py'),'--native','--workers',str(workers),'--output',str(output.resolve())]
    if launch:
        command+=['--launch',launch]
    subprocess.run(command,env=environment,check=True,cwd=ROOT)
    report=json.loads((output/'report.json').read_bytes())
    original=physics_identity(study)==reference['study_sha256']
    if not report['all_stages_settled']:
        raise ValueError('At least one raw reference or device did not meet its stopping criterion.')
    names=[p['name'] for p in study['model']['ports']]
    if original and (report['solver']!=reference['solver'] or report['version']!=reference['version']):
        raise ValueError('A new native solver version needs an independent validation.')
    # Rebuild the modal operator in a fresh process after time stepping. Both the archived
    # reference and the replay therefore measure the fields in the same numerical basis.
    with TemporaryDirectory(dir=output,prefix='.native-port-') as scratch:
        target=Path(scratch).resolve()/'columns.json'
        subprocess.run([str(python),'-m','scripts.project_hierarchy_native_fields',str(output.resolve()),
                        str(target)],cwd=ROOT,env=environment,check=True)
        projection=json.loads(target.read_bytes())
        if ([row['launch'] for row in projection['columns']]!=report['input_ports']
                or projection['wavelength_um']!=report['wavelength_um']):
            raise ValueError('The signed projection is bound to a different frequency or input order.')
        result=review_projection(projection,report,reference,names,original)
        review=Path(scratch)/'review.json'
        review.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        review.replace(output/'signed-port-review.json')
    print(json.dumps(result,indent=2),flush=True)
    return result


def review_projection(projection,report,reference,names,original):
    counts=0
    maximum=0.
    inline_maximum=0.
    inline_failed=0
    if original:
        mapping={round(w,12):i for i,w in enumerate(reference['wavelength_um'])}
        if names!=reference['ports'] or len(mapping)!=len(report['wavelength_um']):
            raise ValueError('Native port order or frequencies differ from the archived study.')
        for f,w in enumerate(report['wavelength_um']):
            index=mapping[round(w,12)]
            for port in range(len(names)):
                for j,row in enumerate(projection['columns']):
                    source=names.index(row['launch'])
                    a=complex(*row['s'][f][port])
                    b=complex(*reference['serial_projection']['s'][index][port][source])
                    err=abs(a-b)
                    maximum=max(maximum,err)
                    if not err<=1e-9+1e-6*abs(b):
                        raise ValueError(f'Fixed-basis replay differs at {w} µm, {names[port]} from {row["launch"]}, by {err}.')
                    counts+=1
                    historical=complex(*reference['s'][index][port][source])
                    delta=abs(complex(*report['s'][f][port][j])-historical)
                    inline_maximum=max(inline_maximum,delta)
                    inline_failed+=int(delta>1e-9+1e-6*abs(historical))
    return dict(unchanged_original=original,matched_complex_samples=counts,maximum_signed_error=maximum,
                measured_wavelengths_um=report['wavelength_um'],input_ports=report['input_ports'],
                actual_device=report['actual_device'],all_stages_settled=True,
                serial_native_projection=projection,legacy_inline_samples_outside_tolerance=inline_failed if original else None,
                legacy_inline_maximum_signed_error=inline_maximum if original else None)


def native(output,workers,launch):
    from scripts.calibrate_multiport import measure_physical_model
    import meep
    study,reference=verify_model()
    if workers not in (1,2,3,4):
        raise ValueError('Use one to four independent local CPU workers.')
    if not 8<=study['resolution']<=40 or not 40<=study['max_after_source_time']<=400:
        raise ValueError('Choose a supported local mesh and ringdown limit.')
    return measure_physical_model(study['model'],output,study['resolution'],study['max_after_source_time'],
             jobs=workers,launch_port=launch,minimum_ringdown=study['minimum_ringdown'],resume=output.exists())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--output',type=Path,default=Path('native-output'))
    p.add_argument('--launch',help='one physical input name; the default measures all four')
    p.add_argument('--native',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--solver-python',help='local native Meep 1.35 interpreter')
    a=p.parse_args()
    if a.native:
        native(a.output,a.workers,a.launch)
    else:
        run(a.output,workers=a.workers,launch=a.launch,solver_python=a.solver_python)

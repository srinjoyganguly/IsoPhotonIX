"""Exercise corrupted artifact rejection on disposable copies of a genuine completed job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def check(source,receipt):
    job=source.name
    original={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.is_file()}
    with tempfile.TemporaryDirectory(prefix='isophotonix-dbr-negative-') as work:
        state=Path(work)
        destination=state/'runs'/job;shutil.copytree(source,destination)
        os.environ['ISOPHOTONIX_DATA_DIR']=work
        from fastapi.testclient import TestClient
        from backend.app import app,manager
        if manager.directory.resolve()!=state/'runs':raise ValueError('Isolated copy store mismatch.')
        with TestClient(app) as c:
            route='/api/jobs/'+job+'/cavity-loss';statuses={}
            def expect(case,code):
                r=c.get(route);statuses[case]=r.status_code
                if r.status_code!=code:raise ValueError((case,code,r.status_code,r.text[:250]))
            def restore(file):shutil.copyfile(source/file,destination/file)
            expect('untouched',200)
            statuses['missing_job']=c.get('/api/jobs/00000000000000000000000000000000/cavity-loss').status_code
            if statuses['missing_job']!=404:raise ValueError('Missing job lookup did not return 404.')
            archive=destination/'arrays.npz';archive.unlink();expect('missing_arrays',409);restore('arrays.npz')
            archive.write_bytes(b'partial zip');expect('corrupt_npz',409);restore('arrays.npz')
            with np.load(archive) as raw:a=dict(raw)
            a['probe_ex']*=0.
            with archive.open('wb') as out:np.savez_compressed(out,**a)
            expect('mismatched_optical_trace',409);restore('arrays.npz')
            path=destination/'config.json';cfg=json.loads(path.read_bytes());cfg['sigma_d_per_um']=.075
            path.write_text(json.dumps(cfg));expect('different_physical_config',409);restore('config.json')
            path=destination/'metadata.json';m=json.loads(path.read_bytes())
            m['loss_accounting']['windows'][1]['partial_kappa_per_um_c']['left']*=2
            path.write_text(json.dumps(m));expect('changed_measured_escape',409);restore('metadata.json')
            m=json.loads(path.read_bytes())
            m['active_model']['threshold_current_density_a_m2']*=1.5
            path.write_text(json.dumps(m));expect('changed_active_normalization',409);restore('metadata.json')
            expect('restored_copy',200)
    after={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.is_file()}
    if original!=after:raise ValueError('Original artifact fingerprint changed.')
    record={'schema':'isophotonix-dbr-artifact-negative-controls-v1','original_job':job,'statuses':statuses,
        'unchanged_original_artifacts':original,'temporary_copy_cleaned':not state.exists()}
    encoded=json.dumps(record,allow_nan=False,indent=2)+'\n'
    with receipt.open('x') as f:f.write(encoded)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('receipt',type=Path)
    a=p.parse_args();check(a.source.resolve(),a.receipt)

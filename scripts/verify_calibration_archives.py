"""Verify pinned archive recovery from the public Git tree and real local historical blobs using the CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.dataset_catalog import calibration_rows,fetch,historical_report_bytes
from check_size_budget import published_tree


def verify(online):
    manifest=json.loads((ROOT/'docs/datasets/manifest.json').read_bytes())
    tree=published_tree(manifest) if online else None
    rows=calibration_rows(ROOT)
    fixtures=[r for r in rows if r.get('regression_fixture')]
    out={'schema':'isophotonix-calibration-archive-recovery-v1','baseline_commit':manifest['baseline_commit'],
         'method':'Fresh detached analysis directory, empty cache, exact archived paths restored by the normal package CLI from the source checkout from local Git history. Independently verify every member against SHA-256; exercise ZIP integrity and historical readouts. The published Git tree supplies independent blob IDs and byte counts.',
         'published_tree':tree,'archives':len(rows),'bytes':sum(r['bytes'] for r in rows),'regression_files':len(fixtures),'regression_bytes':sum(r['bytes'] for r in fixtures)}
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')+os.pathsep+str(ROOT),'OPENBLAS_NUM_THREADS':'1'}
    with tempfile.TemporaryDirectory(prefix='isophotonix-calibration-archive-audit-') as tmp:
        scratch=Path(tmp);d=scratch/'docs/verification';d.mkdir(parents=True)
        gitdir=subprocess.check_output(['git','rev-parse','--absolute-git-dir'],cwd=ROOT,text=True).strip()
        (scratch/'.git').write_text('gitdir: '+gitdir+chr(10))
        cmd=[sys.executable,'-m','isophotonix','datasets','restore','--checkout',str(scratch)]
        check=subprocess.run([*cmd,'--all'],cwd=ROOT,env=env,capture_output=True,text=True)
        if check.returncode:raise ValueError(check.stderr)
        assert len(check.stdout.splitlines())==len(rows)
        members=0
        for row in rows:
            path=scratch/row['path']
            assert path.is_file() and not path.is_symlink() and path.stat().st_size==row['bytes']
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256']
            with ZipFile(path) as z:
                assert z.testzip() is None and z.namelist() and all(name.endswith('.npy') for name in z.namelist())
                members+=len(z.namelist())
        again=subprocess.run([*cmd,'--regression'],cwd=ROOT,env=env,capture_output=True,text=True,check=True)
        assert len(again.stdout.splitlines())==len(fixtures)
        out['all_zip_members_crc_checked']=members
        if online:
            small=min(fixtures,key=lambda r:r['bytes']);download=fetch(ROOT,small['path'],scratch/'download')
            out['independent_public_download']={'id':small['path'],'sha256':hashlib.sha256(download.read_bytes()).hexdigest()}
        # Recompute the finite grating qualifications using original receipts and all restored native arrays.
        import shutil
        from build_grating_meshes import collect, report_paths
        base = ROOT/'docs/verification'
        for f in base.glob('v014-grating-*.json'):shutil.copyfile(f,d/f.name)
        for f in report_paths(base):
            with (d/f.name).open('xb') as stream:
                stream.write(historical_report_bytes(f))
        expected=json.loads((d/'v014-grating-meshes.json').read_bytes())
        calculated=collect(d)
        assert calculated==expected,(type(calculated),type(expected))
        out['reconstructed_grating_meshes']=len(expected['qualified'])
        out['fresh_restore_allocated_bytes']=int(subprocess.check_output(['du','-s','-B1',str(scratch)],text=True).split()[0])
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--online',action='store_true');p.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args();report=verify(a.online);a.receipt.write_text(json.dumps(report,indent=2)+chr(10));print(json.dumps(report))

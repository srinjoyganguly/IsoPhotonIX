"""Check worker lease lifetime across a real service-process crash using isolated local stores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def until(fn,timeout=20):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        result=fn()
        if result:
            return result
        time.sleep(.05)
    raise TimeoutError('Expected local worker state was not observed.')


def worker(root,label):
    # No field arrays are manufactured by the process-lifecycle fixture.
    allocation=bytearray(12*1024*1024)
    for i in range(0,len(allocation),4096):
        allocation[i]=1
    (root/(label+'.started')).write_text(str(os.getpid()))
    until(lambda:(root/(label+'.release')).is_file(),35)
    (root/(label+'.exited')).write_text(str(time.monotonic()))
    return 7


def service(root,label):
    from backend import study_queue
    from backend.jobs import JobManager
    manager=JobManager(root/label/'runs',defer_recovery=True)
    real_capacity=study_queue.capacity
    def capacity(device,directory):
        observed=real_capacity('cpu',directory)
        return {**observed,'gpu_uuid':'fixture','gpu_free_mib':8192,'gpu_total_mib':16384}
    def command(config,directory):
        return [sys.executable,str(Path(__file__).resolve()),'--role','worker','--dir',str(root),'--label',label]
    with patch.object(study_queue,'verify_target'),patch.object(study_queue,'capacity',side_effect=capacity),patch.object(manager,'_command',side_effect=command):
        manager.start()
        try:
            job=manager.submit({'solver':'fdtdx','device':'gpu','case':'process-lifecycle-fixture'},
                project_snapshot=(b'{}',{'id':'fixture-project','study_id':'lifecycle'}),
                queue_options=('normal',[],{'cells':100,'estimated_steps':15,'planning_memory_mib':1}))
            (root/(label+'.job')).write_text(job['id'])
            until(lambda:manager.get(job['id'])['status'] in ('completed','failed','cancelled'),35)
        finally:
            manager.shutdown()
    return 0


def evaluate():
    from backend.jobs import JobManager
    with tempfile.TemporaryDirectory(prefix='isophotonix-lease-test-') as tmp:
        root=Path(tmp)
        runtime=root/'xdg'
        runtime.mkdir(mode=0o700)
        env={**os.environ,'XDG_RUNTIME_DIR':str(runtime)}
        def launch(label):
            return subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--role','service','--dir',str(root),'--label',label],
                                    cwd=ROOT,env=env,stdout=subprocess.DEVNULL)
        a=launch('owner')
        b=None
        try:
            until(lambda:(root/'owner.started').is_file())
            original=(root/'owner.job').read_text()
            owner_pid=int((root/'owner.started').read_text())
            a.kill()
            if a.wait(5)==0:
                raise RuntimeError('Expected abrupt service termination.')
            recovery=JobManager(root/'owner/runs',defer_recovery=True)
            recovery.start()
            try:
                state=recovery.get(original)
                assert state['status']=='failed' and 'restarted' in state['error']
                assert len(recovery.jobs)==1 and Path('/proc',str(owner_pid)).is_dir()
            finally:
                recovery.shutdown()
            b=launch('next')
            until(lambda:(root/'next.job').is_file())
            path=root/'next/runs'/(root/'next.job').read_text()/'job.json'
            def delayed():
                row=json.loads(path.read_bytes())
                return row if 'GPU worker to exit' in row.get('waiting_for','') else None
            held=until(delayed)
            assert held['status']=='queued' and not (root/'next.started').exists()
            (root/'owner.release').touch()
            until(lambda:(root/'next.started').is_file())
            assert (root/'owner.exited').is_file()
            time.sleep(.55)
            (root/'next.release').touch()
            assert b.wait(10)==0
            terminal=json.loads(path.read_bytes())
            assert terminal['status']=='failed' and 'code 7' in terminal['error']
            metrics=terminal['host_memory_observation']
            assert metrics['samples']>=2 and metrics['max_rss_kib']>=12*1024
            assert metrics['max_observed_kernel_hwm_kib']>=metrics['max_rss_kib']
            return {'schema':'isophotonix-worker-crash-recovery-v1','original_service_killed_by_test':True,
                'original_worker_survived_service_crash':True,'interrupted_record_status':state['status'],
                'duplicate_jobs':0,'independent_store_wait_reason':held['waiting_for'],'concurrent_workers':False,
                'terminal_failure_status':terminal['status'],'terminal_error':terminal['error'],
                'host_memory_observation':metrics,'planned_resources':held['queue']['resources'],
                'physical_scope':'Two real worker processes with an isolated shared Linux file lease. A controlled allocation and exit code exercise crash/recovery; no electromagnetic computation or GPU access was requested by the fixture.'}
        finally:
            for label in ('owner','next'):
                (root/(label+'.release')).touch()
            for process in (a,b):
                if process is not None and process.poll() is None:
                    try:
                        process.wait(5)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role',choices=('verify','service','worker'),default='verify')
    parser.add_argument('--dir',type=Path)
    parser.add_argument('--label',choices=('owner','next'))
    parser.add_argument('--receipt',type=Path)
    a=parser.parse_args()
    if a.role=='worker':
        raise SystemExit(worker(a.dir,a.label))
    if a.role=='service':
        raise SystemExit(service(a.dir,a.label))
    report=evaluate()
    text=json.dumps(report,indent=2)+'\n'
    if a.receipt:
        a.receipt.write_text(text)
    print(text)

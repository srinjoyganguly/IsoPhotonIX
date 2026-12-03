"""Exercise a durable project queue across a real service restart and compare two native runs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from isophotonix.queue import call


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True, help='new disposable state directory')
    parser.add_argument('--baseline', type=Path, required=True, help='completed Meep project run, including native arrays')
    parser.add_argument('--report', type=Path, required=True, help='new JSON receipt')
    parser.add_argument('--installed-python', type=Path, help='launch the installed wheel from outside the source checkout')
    args = parser.parse_args()
    state = args.state.resolve()
    if args.report.exists():
        raise ValueError('Choose a new receipt file.')
    project = json.loads((args.baseline/'project.json').read_bytes())
    study = project['studies'][0]
    check((study['settings']['solver'],study['settings']['device']) == ('meep','cpu'), 'Expected measured Meep/CPU baseline.')
    state.mkdir(parents=True, exist_ok=False)
    runs = state/'runs'
    runs.mkdir()
    path = '/api/projects/' + study['id'] + '/queue'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    from backend.runtime import interpreter
    env = {**os.environ, 'ISOPHOTONIX_DATA_DIR': str(state), 'MEEP_PYTHON': str(interpreter('meep','cpu'))}
    def launch(log):
        command = [sys.executable, '-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', str(port)]
        cwd = ROOT
        settings = env.copy()
        if args.installed_python:
            command = [str(args.installed_python.absolute()), '-m', 'isophotonix', 'web', '--port', str(port)]
            cwd = state
            settings.pop('PYTHONPATH', None)
        p = subprocess.Popen(command, cwd=cwd, env=settings, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(150):
                if p.poll() is not None:
                    raise RuntimeError('Verification service exited during startup.')
                try:
                    call('GET','/api/health',port)
                    return p
                except OSError:
                    time.sleep(.1)
            raise RuntimeError('Verification service did not become ready.')
        except BaseException:
            p.terminate()
            p.wait(timeout=15)
            raise
    service = None
    started = time.monotonic()
    with (state/'service.log').open('w') as log:
        try:
            with (runs/'.worker-slot.lock').open('a') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX)
                service = launch(log)
                first = call('POST',path,port,project)
                second = call('POST',path+'?'+urlencode({'priority':'high','after':first['id']}),port,project)
                third = call('POST',path+'?priority=low',port,project)
                cancelled = call('POST','/api/jobs/'+third['id']+'/cancel',port,{})
                check(cancelled['status']=='cancelled','Waiting cancellation failed.')
                service.terminate()
                service.wait(timeout=20)
                records = [json.loads((runs/j['id']/'job.json').read_bytes()) for j in (first,second,third)]
                check([j['status'] for j in records]==['queued','queued','cancelled'], 'Queue did not survive graceful shutdown.')
                check(all(not (runs/j['id']/'worker.log').exists() for j in records), 'A held worker lease was violated.')
                service = launch(log)
                waiting = call('GET','/api/queue',port)
                check({j['id'] for j in waiting['jobs']}=={first['id'],second['id']}, 'Restart did not restore the two jobs.')
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if not call('GET','/api/queue',port)['jobs']:
                    break
                time.sleep(.5)
            jobs = [call('GET','/api/jobs/'+j['id'],port) for j in (first,second)]
            check(all(j['status']=='completed' for j in jobs), 'A real queued run failed: '+str([j.get('error') for j in jobs]))
            check(jobs[0]['started_at'] < jobs[1]['started_at'], 'Dependency launch order is incorrect.')
            baseline_sha = sha(args.baseline/'arrays.npz')
            results = []
            for j in jobs:
                folder = runs/j['id']
                check(sha(folder/'arrays.npz')==baseline_sha, 'Native numerical archive differs from the known real result.')
                check(sha(folder/'project.json')==j['queue']['project_sha256'], 'Submitted snapshot changed.')
                check(j.get('result',{}).get('actual_device','').lower()=='cpu', 'Actual backend was not CPU.')
                results.append({k:j[k] for k in ('id','started_at','elapsed_s','admission','queue')})
            receipt = {'schema':1,'baseline':args.baseline.name,'solver':'Meep','actual_device':'cpu',
                       'native_archive_sha256':baseline_sha,'jobs':results,'cancelled_job':third['id'],
                       'installed_package': bool(args.installed_python), 'real_solver_runs':2,'restart_restored_job_ids':True,'native_arrays_bit_identical':True,
                       'fixed_inputs_and_implementation_verified':True,'worker_slots':1,
                       'wall_seconds':time.monotonic()-started}
            with args.report.open('x') as output:
                json.dump(receipt,output,indent=2,allow_nan=False)
                output.write('\n')
        finally:
            if service is not None and service.poll() is None:
                service.terminate()
                service.wait(timeout=20)


if __name__ == '__main__':
    main()

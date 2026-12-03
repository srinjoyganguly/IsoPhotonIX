import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import study_queue
from .runtime import ROOT, clean_log, data_root, interpreter, worker_env


def wait_for_worker(process, timeout, observation):
    """Bounded parent-side observation of the actual Linux worker process."""
    status=Path('/proc')/str(process.pid)/'status'
    deadline=time.monotonic()+timeout
    while True:
        try:
            fields={}
            for line in status.read_text().splitlines():
                key,_,value=line.partition(':')
                if key in ('VmRSS','VmHWM') and value.endswith(' kB'):
                    fields[key]=int(value.split()[0])
            if 'VmRSS' in fields:
                observation['samples']+=1
                observation['max_rss_kib']=max(observation['max_rss_kib'] or 0,fields['VmRSS'])
                if 'VmHWM' in fields:
                    observation['max_observed_kernel_hwm_kib']=max(observation['max_observed_kernel_hwm_kib'] or 0,fields['VmHWM'])
        except (OSError,ValueError):
            # A worker can exit before its first sample, or procfs may be unavailable.
            pass
        remaining=deadline-time.monotonic()
        if remaining<=0:
            code=process.poll()
            if code is None:
                raise subprocess.TimeoutExpired(process.args,timeout)
            return code
        try:
            return process.wait(timeout=min(.25,remaining))
        except subprocess.TimeoutExpired:
            continue


class JobManager:
    def __init__(self, directory=None, *, defer_recovery=False):
        self.directory = Path(directory or data_root()/"runs")
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.dispatcher = None
        self.closing = False
        self.jobs = {}
        self.processes = {}
        self._deferred = defer_recovery
        self._store_lock = None
        if defer_recovery:
            self._reload(recover=False)
        else:
            # Standalone callers historically recover on construction.
            with self._claim_store():
                self._reload(recover=True)

    def _claim_store(self):
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        guard = (self.directory / ".service.lock").open("a")
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            guard.close()
            raise RuntimeError(f"Another workbench service is using the run store {self.directory}.") from exc
        except BaseException:
            guard.close()
            raise
        return guard

    def _reload(self, *, recover):
        jobs = {}
        for path in self.directory.glob("*/job.json"):
            try:
                job = json.loads(path.read_text())
                if job["id"] != path.parent.name:
                    continue
                interrupted = job["status"] in ("queued", "running")
            except (ValueError, KeyError, OSError, TypeError):
                continue
            durable_waiter = job['status'] == 'queued' and isinstance(job.get('queue'), dict) and job['queue'].get('version') == 1
            if recover and interrupted and not durable_waiter:
                job.update(status="failed", error="Service restarted before completion. Run again.")
                self._save(job)
            jobs[job["id"]] = job
        self.jobs = jobs

    def start(self):
        """Claim the store before treating any queued or running record as interrupted."""
        with self.lock:
            if self._store_lock is not None:
                raise RuntimeError("This workbench service already owns the run store.")
            guard = self._claim_store()
            try:
                self._reload(recover=True)
            except BaseException:
                guard.close()
                raise
            self._store_lock = guard
            self.closing = False
            self._schedule()

    def _require_active(self):
        if self._deferred and self._store_lock is None:
            raise RuntimeError("The workbench service must own the run store before changing jobs.")

    def _save(self, job):
        path = self.directory/job["id"]/"job.json"
        temporary = path.with_suffix(".tmp")
        with temporary.open('w') as stream:
            json.dump(job, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)

    def get(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError(job_id)
            job = dict(self.jobs[job_id])
            log = self.directory/job_id/"worker.log"
            job["logs"] = ""
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 72000))
                    job["logs"] = clean_log(stream.read().decode(errors="replace")[-18000:])
            if job.get('config',{}).get('study_type') == 'waveguide-ports-2d':
                stages = [line[11:].strip() for line in job['logs'].splitlines() if line.startswith('PORT_STAGE=')]
                stage = 'complete' if job['status'] == 'completed' else stages[-1] if stages else 'reference'
                if stage in ('reference','device','normalization','complete'):
                    job['port_progress'] = {'stage':stage,'message':{'reference':'Measuring straight-guide incident reference','device':'Simulating the requested device','normalization':'Checking settling and normalizing signed power','complete':'Reference and device outputs recorded'}[stage]}
            if job.get('config',{}).get('study_type') in ('waveguide-ports-3d','taper-ports-3d'):
                stages = [line[11:].strip() for line in job['logs'].splitlines() if line.startswith('PORT_STAGE=')]
                stage = 'complete' if job['status'] == 'completed' else stages[-1] if stages else 'reference_forward'
                labels = {'reference_forward':'Reference excitation from port 1', 'device_forward':'Device excitation from port 1',
                          'reference_reverse':'Reference excitation from port 2', 'device_reverse':'Device excitation from port 2',
                          'normalization':'Auditing complex modal amplitudes', 'complete':'Four directional runs recorded'}
                if stage in labels:
                    job['port_progress'] = {'stage':stage,'message':labels[stage]}
            return job

    def submit(self, config, *, project_snapshot=None, queue_options=None, mesh_request=None, sweep_request=None):
        with self.lock:
            self._require_active()
            config = json.loads(json.dumps(config))
            if self.closing:
                raise RuntimeError("The local service is stopping.")
            if queue_options is None and any(j["status"] in ("queued", "running") for j in self.jobs.values()):
                raise RuntimeError("A simulation is already active. Wait for it or cancel it before starting another.")
            job_id = uuid.uuid4().hex
            output = self.directory/job_id
            config_bytes = json.dumps(config, indent=2, allow_nan=False).encode()
            record = None
            if queue_options is not None:
                if self._store_lock is None or project_snapshot is None:
                    raise RuntimeError("Persistent scheduling requires an active project service.")
                priority, after, estimate = queue_options
                if priority not in study_queue.PRIORITIES or len(after) > 8 or len(set(after)) != len(after):
                    raise ValueError("Choose a valid priority and up to eight distinct dependencies.")
                batch = mesh_request if mesh_request is not None else sweep_request
                batch_kind, case_key = ('mesh_request', 'resolution') if mesh_request is not None else ('sweep_request', 'index')
                if batch is not None:
                    for previous in self.jobs.values():
                        prior = previous.get('queue', {}).get(batch_kind)
                        if prior is None or prior['request_id'] != batch['request_id']:
                            continue
                        if prior['plan_sha256'] != batch['plan_sha256']:
                            label = 'mesh' if mesh_request is not None else 'parameter'
                            raise ValueError(f'This request ID already belongs to a different {label} plan.')
                        if prior[case_key] == batch[case_key]:
                            return dict(previous)
                for dependency in after:
                    other = self.jobs.get(dependency)
                    if not other or other.get('project', {}).get('id') != project_snapshot[1]['id']:
                        raise ValueError("Dependencies must be existing runs in this project.")
                    if other['status'] in ('failed', 'cancelled'):
                        raise ValueError("A prerequisite has failed or was cancelled.")
                if sum(j['status'] == 'queued' for j in self.jobs.values()) >= study_queue.LIMIT:
                    raise RuntimeError("The local queue is full.")
                sequence = 1 + max((j.get('queue', {}).get('sequence', 0) for j in self.jobs.values()), default=0)
                record = study_queue.make_record(config_bytes, project_snapshot[0], estimate, priority, after, sequence)
                if batch is not None:
                    record[batch_kind] = dict(batch)
                observation = study_queue.capacity(config['device'], self.directory)
                study_queue.resource_state(record['resources'], observation, config['device'])
            output.mkdir()
            job = {"id": job_id, "status": "queued", "config": config,
                   "created_at": datetime.now(timezone.utc).isoformat(), "error": None}
            try:
                (output / 'config.json').write_bytes(config_bytes)
                if record is not None:
                    job['queue'] = record
                if project_snapshot is not None:
                    data, job['project'] = project_snapshot
                    (output / 'project.json').write_bytes(data)
                self._save(job)
                self.jobs[job_id] = job
                self._schedule()
            except Exception:
                self.jobs.pop(job_id, None)
                for name in ('config.json', 'project.json', 'job.tmp', 'job.json'):
                    (output / name).unlink(missing_ok=True)
                output.rmdir()
                raise
            return dict(job)

    def calibration_can_resume(self, job):
        if job.get('config',{}).get('study_type')!='calibrated-component':
            return False
        if job['status'] not in ('cancelled','failed') or job['id'] in self.processes:
            return False
        output=self.directory/job['id']
        return ((output/'replay/manifest.json').is_file() and (output/'checkpoints').is_dir()
                and not (output/'calculation').exists())

    def resume_calibration(self, job_id):
        with self.lock:
            self._require_active()
            job=self.jobs[job_id]
            if not self.calibration_can_resume(job):
                raise RuntimeError('There is no interrupted calibrated study to resume.')
            if any(record['status'] in ('queued','running') for record in self.jobs.values()):
                raise RuntimeError('Another simulation is active.')
            job.update(status='queued',error=None,attempt=job.get('attempt',1)+1)
            self._save(job)
            self._schedule()
            return dict(job)

    def _schedule(self):
        if self.closing:
            return
        if self.dispatcher is None and any(job['status'] == 'queued' for job in self.jobs.values()):
            self.dispatcher = threading.Thread(target=self._dispatch, name='isophotonix-job-queue', daemon=True)
            try:
                self.dispatcher.start()
            except Exception:
                self.dispatcher = None
                raise
        self.changed.notify_all()

    def _waiting(self, job, message):
        if job.get('waiting_for') != message:
            job['waiting_for'] = message
            self._save(job)

    def _ready(self):
        pending = [job for job in self.jobs.values() if job['status'] == 'queued']
        pending.sort(key=lambda job: (study_queue.PRIORITIES.get(job.get('queue', {}).get('priority'), 1),
                                      job.get('queue', {}).get('sequence', 0), job['id']))
        observed = {}
        for job in pending:
            record = job.get('queue')
            if record is None:
                return job
            try:
                after = [self.jobs[key]['status'] for key in record['after']]
                if any(status in ('failed', 'cancelled') for status in after):
                    raise ValueError("A prerequisite failed or was cancelled. Review it before resubmitting.")
                if any(status != 'completed' for status in after):
                    self._waiting(job, 'Waiting for a prerequisite.')
                    continue
                device = job['config']['device']
                if device not in observed:
                    observed[device] = study_queue.capacity(device, self.directory)
                reason = study_queue.resource_state(record['resources'], observed[device], device)
                if reason:
                    self._waiting(job, reason)
                    continue
                job['admission'] = observed[device]
                return job
            except (ValueError, KeyError, OSError) as exc:
                job.update(status='failed', error=clean_log(str(exc)))
                self._save(job)
        return None

    def _dispatch(self):
        reschedule = True
        # The OS lease is inherited by the worker. A surviving subprocess cannot overlap
        # the next launch from this run store even if its controlling service crashes.
        try:
            while True:
                with self.changed:
                    if self.closing or not any(j['status'] == 'queued' for j in self.jobs.values()):
                        return
                    job = self._ready()
                    if job is None:
                        self.changed.wait(timeout=2)
                        continue
                    try:
                        slot = os.open(self.directory/'.worker-slot.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    except OSError as exc:
                        job.update(status='failed', error=clean_log(f'Cannot acquire the local worker lease: {exc}'))
                        self._save(job)
                        continue
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        os.close(slot)
                        self._waiting(job, 'Waiting for the previous local worker to exit.')
                        self.changed.wait(timeout=1)
                        continue
                    slots = [slot]
                    if job['config']['device'] == 'gpu':
                        try:
                            gpu = study_queue.gpu_slot()
                            slots.append(gpu)
                            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            for fd in slots:
                                os.close(fd)
                            self._waiting(job, 'Waiting for another local IsoPhotonIX GPU worker to exit.')
                            self.changed.wait(timeout=1)
                            continue
                        except (OSError, ValueError) as exc:
                            for fd in slots:
                                os.close(fd)
                            job.update(status='failed', error=clean_log(str(exc)))
                            self._save(job)
                            continue
                    job.pop('waiting_for', None)
                try:
                    self._run(job['id'], tuple(slots))
                finally:
                    for fd in slots:
                        os.close(fd)
        except OSError:
            # A disappearing or unwritable run store cannot safely launch more work.
            # Reopening the service restores pending records from its durable state.
            reschedule = False
            raise
        finally:
            with self.changed:
                self.dispatcher = None
                if reschedule and not self.closing and any(j['status'] == 'queued' for j in self.jobs.values()):
                    self._schedule()

    def queue_status(self):
        with self.lock:
            records = [j for j in self.jobs.values() if j['status'] in ('queued', 'running')]
            records.sort(key=lambda j: (j['status'] != 'running',
                                        study_queue.PRIORITIES.get(j.get('queue', {}).get('priority'), 1),
                                        j.get('queue', {}).get('sequence', 0), j['id']))
            items = []
            for j in records:
                item = {k: j[k] for k in ('id', 'status', 'project', 'created_at', 'started_at', 'waiting_for') if k in j}
                item['solver'] = j['config']['solver']
                item['device'] = j['config']['device']
                item['priority'] = j.get('queue', {}).get('priority', 'normal')
                item['after'] = j.get('queue', {}).get('after', [])
                items.append(item)
            return {'concurrent_workers': 1, 'waiting_limit': study_queue.LIMIT, 'jobs': items}

    def _command(self, config, output):
        if config.get('study_type') == 'calibrated-component':
            return [sys.executable, '-m', 'backend.calibrations', str(output)]
        return [interpreter(config["solver"], config["device"]), "-m", "backend.worker", str(output/"config.json"), str(output)]

    def _run(self, job_id, slots):
        started = time.monotonic()
        output = self.directory/job_id
        try:
            if 'queue' in self.jobs[job_id]:
                study_queue.verify_target(self.jobs[job_id]['config'])
            with self.lock:
                job = self.jobs[job_id]
                if self.closing or job["status"] != "queued":
                    return
                if 'queue' in job:
                    study_queue.check_inputs(job, output)
                config = job["config"]
                # Persist launch intent before starting a process. A crash between these
                # operations can leave an interrupted job, never a duplicate queued launch.
                job.update(status='running', started_at=datetime.now(timezone.utc).isoformat())
                self._save(job)
                resumed = job.get('attempt',1)>1
                log = (output/"worker.log").open("a" if resumed else "w")
                if resumed:
                    log.write(f"\nResuming saved calibration, attempt {job['attempt']}.\n")
                    log.flush()
                try:
                    process = subprocess.Popen(self._command(config, output), cwd=ROOT,
                        env=worker_env(config["solver"], config["device"]), stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True, pass_fds=slots)
                finally:
                    log.close()
                self.processes[job_id] = process
            try:
                limit = 1200 if config.get('study_type') in ('waveguide-ports-3d','taper-ports-3d') else 300
                if config.get('study_type') == 'calibrated-component':
                    limit = 6*60*60
                observation={'source':'Linux procfs for primary worker PID; child and GPU memory excluded',
                             'poll_interval_s':.25,'samples':0,'max_rss_kib':None,'max_observed_kernel_hwm_kib':None}
                try:
                    code=wait_for_worker(process,limit,observation)
                finally:
                    # Save this observation through the normal terminal transition for
                    # failures, completions and cancellations, preserving older records.
                    with self.lock:
                        job['host_memory_observation']=observation
                        if job['status']=='cancelled':
                            self._save(job)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise RuntimeError(f"Simulation exceeded its {limit//60}-minute local worker limit and was stopped.")
            with self.lock:
                if job["status"] == "cancelled":
                    return
                if code != 0:
                    raise RuntimeError(f"Solver worker exited with code {code}. See the run log for the cause; no fallback was attempted.")
                if config.get('study_type') == 'calibrated-component':
                    numerical = output/'calculation'
                    if not (numerical/'arrays.npz').is_file() or not (numerical/'report.json').is_file():
                        raise RuntimeError('Calibration ended without the measured report and arrays.')
                    report=json.loads((numerical/'report.json').read_text())
                    actual=report.get('actual_device')
                    if actual is None and report.get('solver')=='Meep CPU':
                        actual='CPU'
                    result={'case':config['case'],'solver':config['solver'],'device':config['device'],
                            'actual_device':actual,'device_name':report.get('device_name')}
                else:
                    if not (output/"arrays.npz").exists() or not (output/"metadata.json").exists():
                        raise RuntimeError("Solver exited without numerical results.")
                    import zipfile
                    with zipfile.ZipFile(output/'arrays.npz') as archive:
                        if not any(info.filename.endswith('.npy') and info.file_size>0 for info in archive.infolist()):
                            raise ValueError('Native worker produced an empty numerical archive.')
                    result = json.loads((output/"metadata.json").read_text())
                    from .solver_environment import native_target_matches
                    if result.get('config') != config or not native_target_matches(config,result):
                        raise ValueError('Native worker metadata differs from the submitted configuration or execution target.')
                job.update(status="completed", result=result, elapsed_s=round(time.monotonic()-started, 3))
                self._save(job)
        except Exception as exc:
            with self.lock:
                job = self.jobs[job_id]
                if job["status"] != "cancelled":
                    job.update(status="failed", error=clean_log(str(exc)), elapsed_s=round(time.monotonic()-started, 3))
                    self._save(job)
        finally:
            with self.lock:
                self.processes.pop(job_id, None)

    def cancel(self, job_id):
        with self.lock:
            self._require_active()
            job = self.jobs[job_id]
            if job["status"] not in ("queued", "running"):
                return self.get(job_id)
            process = self.processes.get(job_id)
            if process and process.poll() is None:
                # Kill the isolated process group, including any solver children.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
            job.update(status="cancelled", error="Cancelled by user. Partial arrays are not a completed result.")
            self._save(job)
            self.changed.notify_all()
            return self.get(job_id)

    def shutdown(self):
        with self.lock:
            if self._deferred and self._store_lock is None:
                return
            self.closing = True
            for job_id, job in self.jobs.items():
                if job['status'] == 'running' or (job['status'] == 'queued' and 'queue' not in job):
                    self.cancel(job_id)
            self.changed.notify_all()
            thread = self.dispatcher
        if thread is not None:
            thread.join()
        with self.lock:
            if self._store_lock is not None:
                self._store_lock.close()
                self._store_lock = None

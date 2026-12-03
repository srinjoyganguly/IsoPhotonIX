"""Scheduler lifecycle tests use deliberately failing worker commands or a held OS lease."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from backend import study_queue
from backend.jobs import JobManager


class StudyQueueTests(unittest.TestCase):
    def setUp(self):
        self.space = tempfile.TemporaryDirectory()
        self.addCleanup(self.space.cleanup)
        self.directory = Path(self.space.name) / 'runs'
        self.manager = JobManager(self.directory, defer_recovery=True)
        self.manager.start()
        self.addCleanup(self.manager.shutdown)
        target = patch.object(study_queue, 'verify_target')
        target.start()
        self.addCleanup(target.stop)
        self.source = patch.object(study_queue, 'implementation_id', return_value='1'*64)
        self.source.start()
        self.addCleanup(self.source.stop)

    def submit(self, label, priority='normal', after=()):
        return self.manager.submit({'solver': 'meep', 'device': 'cpu', 'label': label},
            project_snapshot=(b'{"fixture":true}', {'id': 'test-project', 'study_id': 'field'}),
            queue_options=(priority, after, {'cells': 1000, 'estimated_steps': 20, 'planning_memory_mib': 1}))

    @contextmanager
    def occupied(self):
        with (self.directory/'.worker-slot.lock').open('a') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            yield

    def until(self, predicate):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.025)
        self.fail('Timed out waiting for a scheduler transition.')

    def test_mesh_request_survives_restart_and_rejects_changed_plan(self):
        inputs = dict(project_snapshot=(b'{}', {'id': 'bench', 'study_id': 'port-1'}),
                      queue_options=('normal', [], {'cells': 1000, 'estimated_steps': 20, 'planning_memory_mib': 32}))
        identity = {'request_id': '296b9749-d878-4ebe-9ee5-5859f4402238', 'plan_sha256': 'a'*64, 'resolution': 16}
        config = {'solver':'meep', 'device':'cpu', 'resolution':16}
        with self.occupied():
            first = self.manager.submit(config, **inputs, mesh_request=identity)
            self.manager.shutdown()
            self.manager.start()
            duplicate = self.manager.submit(config, **inputs, mesh_request=identity)
            self.assertEqual(first['id'], duplicate['id'])
            with self.assertRaisesRegex(ValueError, 'different mesh plan'):
                self.manager.submit(config, **inputs, mesh_request={**identity,'plan_sha256':'b'*64})
            second = self.manager.submit({**config,'resolution':18}, **inputs, mesh_request={**identity,'resolution':18})
            self.assertNotEqual(first['id'],second['id'])
            self.assertEqual(len(self.manager.jobs),2)
            self.manager.cancel(first['id'])
            self.manager.cancel(second['id'])
            self.assertEqual(self.manager.submit(config, **inputs, mesh_request=identity)['status'],'cancelled')

    def test_priority_and_fifo_skip_a_failed_dependency(self):
        output = self.directory.parent/'order'
        def command(config, unused):
            body = "from pathlib import Path; import sys; f=Path(sys.argv[1]).open('a'); f.write(sys.argv[2]+'\\n'); f.close(); sys.exit(7)"
            return [sys.executable, '-c', body, str(output), config['label']]
        with patch.object(self.manager, '_command', side_effect=command):
            with self.occupied():
                low = self.submit('low', 'low')
                self.submit('first', 'high')
                self.submit('second', 'high')
                dependent = self.submit('dependent', 'high', [low['id']])
                self.assertFalse(output.exists())
            self.until(lambda: not self.manager.queue_status()['jobs'])
        self.assertEqual(output.read_text().splitlines(), ['first','second','low'])
        self.assertIn('prerequisite', self.manager.get(dependent['id'])['error'])

    def test_restart_retains_queued_input_and_detects_source_and_file_changes(self):
        with self.occupied():
            first = self.submit('altered')
            second = self.submit('changed source')
            queued = self.manager.get(first['id'])['queue']
            self.manager.shutdown()
            self.assertEqual(json.loads((self.directory/first['id']/'job.json').read_text())['status'], 'queued')
            (self.directory/first['id']/'config.json').write_text('{}')
            self.manager.start()
            self.assertEqual(self.manager.get(first['id'])['queue'], queued)
            self.source.stop()
            different = patch.object(study_queue, 'implementation_id', return_value='2'*64)
            different.start()
            self.addCleanup(different.stop)
        self.until(lambda: not self.manager.queue_status()['jobs'])
        self.assertIn('configuration changed', self.manager.get(first['id'])['error'])
        self.assertIn('implementation changed', self.manager.get(second['id'])['error'])
        self.assertFalse((self.directory/first['id']/'worker.log').exists())

    def test_cancel_held_job_and_bound_queue(self):
        with patch.object(study_queue, 'LIMIT', 1), self.occupied():
            job = self.submit('kept')
            with self.assertRaisesRegex(RuntimeError, 'full'):
                self.submit('excess')
            self.manager.cancel(job['id'])
            self.assertEqual(self.manager.get(job['id'])['status'], 'cancelled')
            with self.assertRaisesRegex(ValueError, 'prerequisite'):
                self.submit('cancelled parent', after=[job['id']])
            with self.assertRaisesRegex(ValueError, 'existing runs'):
                self.submit('unknown parent', after=['absent'])
        self.assertFalse((self.directory/job['id']/'worker.log').exists())

    def test_capacity_uses_host_disk_and_selected_gpu(self):
        req = {'planning_memory_mib': 400, 'planning_disk_mib': 64}
        avail = {'host_free_mib': 600, 'host_total_mib': 800, 'disk_free_mib': 100, 'disk_total_mib': 200,
                 'gpu_free_mib': 400, 'gpu_total_mib': 1000}
        self.assertIsNone(study_queue.resource_state(req, avail, 'cpu'))
        self.assertIn('Waiting for gpu', study_queue.resource_state(req, avail, 'gpu'))
        self.assertIn('Waiting for disk', study_queue.resource_state(req, {**avail,'disk_free_mib': 60}, 'cpu'))
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            study_queue.resource_state(req, {**avail,'gpu_total_mib': 499}, 'gpu')

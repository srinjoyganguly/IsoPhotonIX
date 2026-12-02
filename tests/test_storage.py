import asyncio
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
from backend import app as service
from backend.storage import ATTRIBUTE, NAMESPACE, artifact, plan, usage


class StorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name)
        self.scratch = self.state / NAMESPACE

    def abandon(self, kind):
        # An exited worker drops its kernel locks but leaves its authentic file.
        child = os.fork()
        if not child:
            try:
                with artifact(self.state, kind) as stream:
                    stream.write(b'owned bytes')
                    stream.flush()
                    os._exit(0)
            except BaseException:
                os._exit(2)
        self.assertEqual(os.waitpid(child, 0)[1], 0)
        return next(self.scratch.glob(kind + '-*'))

    def test_ownership_and_scope(self):
        stale = self.abandon('temporary')
        build = self.abandon('builds')
        evidence = self.state / 'runs'
        evidence.mkdir()
        pinned = evidence / 'measurement'
        pinned.write_bytes(b'original data')
        for i, action in enumerate(('symlink','hardlink','newinode')):
            fake = self.scratch / ('temporary-' + str(i)*32)
            if action == 'symlink':
                fake.symlink_to(pinned)
            elif action == 'hardlink':
                os.link(pinned, fake)
            else:
                fake.write_bytes(b'foreign')
                os.setxattr(fake, ATTRIBUTE, os.getxattr(stale, ATTRIBUTE))
        with artifact(self.state, 'temporary') as live:
            self.assertGreater(plan(self.state, ['temporary'])['eligible_bytes'], 0)
            result = plan(self.state, ['temporary'], apply=True)
            self.assertCountEqual([e['status'] for e in result['entries']],
                                  ['protected']*3+['removed','active','out-of-scope'])
            self.assertEqual(os.fstat(live.fileno()).st_nlink, 1)
        self.assertFalse(stale.exists())
        self.assertTrue(build.exists())
        self.assertEqual(pinned.read_bytes(), b'original data')
        self.assertEqual(len(list(self.scratch.iterdir())), 4)

    def test_preview_fresh_and_redirected_state(self):
        self.assertEqual(plan(self.state)['entries'], [])
        self.assertFalse(self.scratch.exists())
        (self.state/'runs').symlink_to(self.state, target_is_directory=True)
        self.assertEqual(usage(self.state)['groups'][0]['skipped_entries'], 1)
        self.scratch.symlink_to(self.state, target_is_directory=True)
        with self.assertRaises(OSError):
            plan(self.state, apply=True)

    def test_api_genuine_program_download_and_readonly_inspection(self):
        with patch.object(service.manager, 'directory', self.state/'runs'), TestClient(service.app) as client:
            response = client.post('/api/reproduce/calibration', json={'case':'coupler','solver':'meep','device':'cpu'})
            self.assertEqual(response.status_code, 200, response.text[:150] if response.status_code != 200 else '')
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                self.assertTrue(any(n.endswith('.ipynb') for n in archive.namelist()))
            self.assertIn('attachment', response.headers['content-disposition'])
            self.assertEqual(client.get('/api/storage').json()['managed']['entries'], [])
            self.assertNotEqual(client.delete('/api/storage').status_code, 200)

    def test_interrupted_response_releases_lease(self):
        async def fail_send(_):
            raise RuntimeError('simulated disconnected client')

        with patch.object(service.manager, 'directory', self.state/'runs'):
            response = service._archive_response(lambda f: f.write(b'payload'), 'results.zip')
            self.assertEqual(plan(self.state)['entries'][0]['status'], 'active')
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                asyncio.run(response({'type':'http','method':'GET','headers':[], 'asgi':{'spec_version':'2.4'}}, None, fail_send))
            self.assertEqual(plan(self.state)['entries'], [])

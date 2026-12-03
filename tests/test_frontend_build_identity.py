"""The distributed GUI must match both the source inputs and the active browser assets."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from workbench_build import verify_frontend_identity


class StudioBuildIdentityTests(unittest.TestCase):
    def setUp(self):
        self.space = tempfile.TemporaryDirectory()
        self.addCleanup(self.space.cleanup)
        self.root = Path(self.space.name)
        self.front = self.root/'frontend'
        self.dist = self.front/'dist'
        self.files = ['src/App.tsx', 'index.html', 'package.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml', 'tsconfig.json', 'vite.config.ts']
        self.assets = ['index.html', '.vite/manifest.json', 'assets/screen.js']
        for folder, names in [(self.front, self.files), (self.dist, self.assets)]:
            for name in names:
                file = folder/name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('fixture '+name)
        def fingerprint(folder, names):
            content = ''.join(
                name+'\0'+hashlib.sha256((folder/name).read_bytes()).hexdigest()+'\n'
                for name in sorted(names)
            ).encode()
            return {'files':len(names), 'sha256':hashlib.sha256(content).hexdigest()}
        self.record = self.dist/'.vite/build-identity.json'
        self.record.write_text(json.dumps({'schema':'isophotonix-studio-build-v1',
                            'inputs':fingerprint(self.front,self.files),'outputs':fingerprint(self.dist,self.assets)}))

    def check(self):
        return verify_frontend_identity(self.root, {'frontend/dist/'+p for p in self.assets[1:]},
                                       {'frontend/'+p for p in self.files})

    def test_independent_digest_and_changed_source_or_generated_bytes(self):
        self.assertEqual(self.check(), 'frontend/dist/.vite/build-identity.json')
        for p in [self.front/'src/App.tsx', self.front/'pnpm-lock.yaml', self.dist/'assets/screen.js']:
            old = p.read_bytes()
            with self.subTest(path=p.name):
                p.write_bytes(old+b' changed')
                with self.assertRaisesRegex(ValueError,'changed'):
                    self.check()
                p.write_bytes(old)

    def test_missing_source_allowlist_and_indirect_build_files(self):
        extra = self.front/'src/NewTool.tsx'
        extra.write_text('added')
        with self.assertRaisesRegex(ValueError,'allowlist'):
            self.check()
        extra.unlink()
        script = self.dist/'assets/screen.js'
        real = self.root/'moved-script'
        script.rename(real)
        script.symlink_to(real)
        with self.assertRaisesRegex(ValueError,'indirect'):
            self.check()


if __name__=='__main__':
    unittest.main()

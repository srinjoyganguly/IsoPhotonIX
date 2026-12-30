"""The user-facing multiport assembly preserves physical placements and optical basis metadata."""
import io
import json
import unittest
from zipfile import ZipFile

from fastapi.testclient import TestClient
from backend.app import app


class HierarchyApiTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        response=self.client.get('/api/hierarchy/example')
        self.assertEqual(response.status_code,200)
        self.example=response.json()
        self.assembly={k:self.example[k] for k in ('network','placements')}

    def test_complete_offline_records_and_refusal_when_changed(self):
        import gzip
        from pathlib import Path
        from unittest.mock import patch
        base=Path(__file__).resolve().parents[1]/'docs/verification'
        for route,name in (('cavity-benchmark','v010-passive-cavity'),
                           ('hierarchy/example','hierarchical-four-port')):
            ref=json.loads(gzip.decompress((base/(name+'.json.gz')).read_bytes()))
            actual=self.client.get('/api/'+route).json()
            self.assertEqual(actual if route=='cavity-benchmark' else actual['benchmark'],ref)
            with patch("backend.evidence.hashlib") as changed:
                changed.sha256.return_value.hexdigest.return_value='0'*64
                self.assertEqual(self.client.get('/api/'+route).status_code,503)

    def test_four_port_interchange_and_moved_reference_rejected(self):
        model=self.client.post('/api/hierarchy/reduce',json=self.assembly)
        self.assertEqual(model.status_code,200)
        self.assertEqual(len(model.json()['ports']),4)
        exported=self.client.post('/api/hierarchy/touchstone',json=self.assembly)
        self.assertEqual(exported.status_code,200)
        with ZipFile(io.BytesIO(exported.content)) as z:
            payload={'text':z.read('circuit.s4p').decode('ascii'),'basis':json.loads(z.read('optical-basis.json'))}
        replay=self.client.post('/api/hierarchy/import-touchstone',json=payload)
        self.assertEqual(replay.json(),model.json())
        payload['text']=payload['text'].replace('[End]','! edited\n[End]')
        self.assertEqual(self.client.post('/api/hierarchy/import-touchstone',json=payload).status_code,422)
        moved={**self.assembly,'placements':{**self.assembly['placements'],'second':8.}}
        self.assertEqual(self.client.post('/api/hierarchy/reduce',json=moved).status_code,422)

    def test_receipt_is_independent_and_resolves_actual_native_ports(self):
        row=self.example['benchmark']['meshes']['16']['correct']
        self.assertEqual(row['qualification_counts'],{'pass':48,'fail':0,'inconclusive':0})
        self.assertEqual(len(row['samples']),48)
        self.assertEqual(row['external_ports'],[p['name'] for p in self.example['network']['external_ports']])
        self.assertEqual(self.client.post('/api/gds/lvs',json={'mask_base64':'ZmFrZQ==','schematic':self.example['schematic']}).status_code,422)

    def test_portable_hierarchy_matches_separated_ports_and_keeps_mask(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from backend.hierarchy_api import example
        original=example()
        data={key:original[key] for key in ('network','placements','mask_base64','schematic')}
        archive=self.client.post('/api/hierarchy/export',json=data)
        self.assertEqual(archive.status_code,200,archive.content[:100])
        with tempfile.TemporaryDirectory() as name, ZipFile(io.BytesIO(archive.content)) as files:
            root=Path(name)
            files.extractall(root)
            self.assertEqual(files.read('design.gds')[:4],bytes.fromhex('00060002'))
            self.assertEqual(json.loads(files.read('schematic.json')),data['schematic'])
            self.assertEqual(json.loads(files.read('placements.json')),data['placements'])
            code=files.read('run.py').decode()
            book=json.loads(files.read('network.ipynb'))
            self.assertEqual(''.join(book['cells'][1]['source']),code)
            subprocess.run([sys.executable,'run.py'],cwd=root,check=True,capture_output=True)
            self.assertEqual(json.loads((root/'calculated-model.json').read_bytes()),
                             self.client.post('/api/hierarchy/reduce',json=self.assembly).json())
        data['placements']={**data['placements'],'second':7}
        self.assertEqual(self.client.post('/api/hierarchy/export',json=data).status_code,422)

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

import gzip
import json
import unittest
from scripts import class_si30 as c


class Cover(unittest.TestCase):
    def test_dyadic_volume(self):
        payload = b''.join(f'{i} {i+1} 8:2:1\n'.encode() for i in range(256))
        self.assertEqual(c.cover(payload)['visited'],256)
        with self.assertRaises(ValueError):
            c.cover(payload.replace(b'8:2:1',b'9:2:1'))

    def test_controls(self):
        def read(t):
            return json.loads(gzip.decompress(c.PLAN.with_name('class-si30'+t+'.json.gz').read_bytes()))
        proof = read('')
        self.assertEqual(c.p.m.sha(c.CPP),proof['source'])
        for v in proof['proof']:
            self.assertEqual(v['leaves'][0],0)
            self.assertEqual(2*sum(v['leaves']),256+v['visited'])
        check = read('-validation')['fresh']
        self.assertTrue(check['valid'])
        self.assertFalse(check['passed'])
        self.assertEqual([v['joint'] for v in check['laws']],[7719,7742])

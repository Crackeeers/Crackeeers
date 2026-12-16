"""Run with python scripts/test_contract.py. Uses synthetic data only."""
import json
import unittest
from copy import deepcopy
from check import check, unique, root

class Contract(unittest.TestCase):
    def setUp(self):
        self.x = json.loads((root/'assets/examples/demo.jsonl').read_text(encoding='utf8'))
        self.r = self.x['result']
        self.t = self.r['trips'][0]
        self.n = self.t['nodes']

    def test_master(self):
        trip = check(self.x)['trips'][0]
        self.assertNotIn('297', trip)
        self.assertEqual(len(trip['master_chain']), 6)
        self.assertEqual(trip['master_chain'][2]['roles'], ['visit','lodging'])

    def test_gap(self):
        trip = check(self.x, True)['trips'][0]
        self.assertEqual(len(trip['337']['observed_edges']), 5)
        self.assertIsNone(trip['297']['stops'][2])
        self.assertEqual(len(trip['297']['observed_edges']), 3)
        self.assertNotIn(['530100','530700'],trip['297']['observed_edges'])

    def test_quote(self):
        self.n[0]['evidence'] = [['P0','不存在的证据']]
        self.assertRaises(ValueError,check,self.x)

    def test_duplicate_id(self):
        self.n[1]['id'] = self.n[0]['id']
        self.assertRaises(ValueError,check,self.x)

    def test_non_trip(self):
        self.r.update(status='non_trip',trips=[])
        self.assertEqual(check(self.x)['trips'],[])

    def test_two_trips(self):
        self.r['trips'].append(dict(deepcopy(self.t),trip_id='demo-02'))
        self.assertEqual(len(check(self.x)['trips']),2)

    def test_keys(self):
        self.assertRaises(ValueError,json.loads,'{"id":1,"id":2}',object_pairs_hook=unique)

    def test_roles(self):
        self.n[0]['roles'] = ['origin','origin']
        self.assertRaises(ValueError,check,self.x)

    def test_review(self):
        self.n[2].pop('role_evidence',None)
        self.assertTrue(any(f.startswith('role_review:') for f in check(self.x)['flags']))
        self.assertEqual(self.r['flags'],[])

    def test_skipped_stop(self):
        self.t['legs']=[dict(id='L1',from_id='P1',to_id='P3',evidence=self.n[1]['evidence'])]
        self.assertRaises(ValueError,check,self.x)

if __name__ == '__main__':
    unittest.main()

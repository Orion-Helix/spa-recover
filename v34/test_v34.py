"""Regression tests for archived evidence and the screen-to-timer contract. No device needed."""
import unittest,copy
from audit import *
class Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read(root/'live/episodes.json')
        cls.a=read(root/'live/sft/chainA/episode.json')
    def test_bounds(self):
        pts={tuple(point(k)) for k in range(1008)}
        self.assertEqual(len(pts),1008)
        self.assertTrue(all(0<=x<1080 and 0<=y<2400 for x,y in pts))
    def test_pairing(self):
        for m in ['sft','ppo']:
            self.assertEqual(len([e for e in self.rows if e['method']==m]),12)
        self.assertEqual({r['id'] for r in self.rows if r['method']=='sft'},
                         {r['id'] for r in self.rows if r['method']=='ppo'})
    def test_counterfactual_timer(self):
        j=copy.deepcopy(self.a['judges'][1])
        self.assertTrue(validate(j))
        j['params']['seconds']+=1
        with self.assertRaises(AssertionError):validate(j)
    def test_counterfactual_contact(self):
        j=copy.deepcopy(self.a['judges'][0])
        self.assertTrue(validate(j))
        j['params']['name']='NotThatName'
        with self.assertRaises(AssertionError):validate(j)
    def test_read_before_switch(self):
        events=self.a['events']
        t=next(i for i,e in enumerate(events) if e['kind']=='read')
        self.assertEqual(events[t+1]['app'],'clock')
        self.assertEqual(''.join(e['skill'] for e in events[t+2:] if e['skill'].isdigit()),
                         re.sub(r'\D','',events[t]['raw'])[-4:].lstrip('0'))
    def test_disjoint_names(self):
        self.assertFalse(any(r['params'].get('name')=='Demo' for r in self.rows))
if __name__=='__main__':unittest.main()

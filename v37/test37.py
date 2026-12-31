"""Offline tests for the protocol, visual state judge and sparse reward records."""
import unittest
from audit37 import *
class Tests(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(lock(),read37(ROOT/'fit'/'lock.json')['plan'])
        self.assertEqual(len(list(schedule())),72)
        self.assertEqual(len({folder(k,c,s,m) for k,_,_,c,s,m in schedule()}),72)
    def test_target_split(self):
        self.assertFalse(set(FEW)&{c[k] for c in CASES for k in ['goal','start']})
        self.assertFalse(set(GOALS)&{c['goal'] for c in CASES})
        self.assertEqual(len(FEW),6)
    def test_constraints(self):
        for c in CASES:
            self.assertEqual(c['budget'],(c['start']^c['goal']).bit_count()+1+int(c['drop']>=0))
            reach={c['start']}
            for step in range(c['budget']-1):
                if step!=c['drop']:reach={s^(1<<a) for s in reach for a in range(5) if s^(1<<a) in STATES}
            self.assertIn(c['goal'],reach)
        self.assertNotIn(CASES[0]['start']^1,STATES)
        self.assertNotIn(CASES[1]['start']^16,STATES)
    def test_balanced(self):
        for group in DOMAINS:
            for c in CASES:
                for seed in SEEDS:
                    self.assertCountEqual([m for k,_,_,t,s,m in schedule() if (k,t,s)==(group,c,seed)],MODES)
    def test_bank(self):
        for app in APPS:
            j=Judge(app)
            self.assertEqual([j.read(screen(app,i)) for i in range(1,32)],list(range(1,32)))
    def test_proposals(self):
        for app in APPS:
            self.assertEqual(len(centers(app)),5)
            for (x,y),(l,t,r,b) in zip(centers(app),boxes(app)):
                self.assertTrue(l<x<r and 275<t<y<b<2100)
    def test_training(self):
        training=trained()
        self.assertEqual(sum(x['episodes'] for x in training),768)
    def test_all_failures_in_denominator(self):
        rows=[dict(method=m,group='transfer',id='swap',passed=m=='sft',reason='pass' if m=='sft' else 'wrong',
                   seed=37,drop=m=='sft') for m in MODES]
        x=groupstats(rows)['transfer']
        self.assertEqual(x['ppo']['stress'],[0,1])
        self.assertEqual(x['ppo']['fired'],0)
        self.assertEqual(x['pairs'],{'sft':1})
    def test_offline_rollout_replay(self):
        data=read37(ROOT/'diagnostic.json')
        self.assertEqual(len(data),30)
        for x in data:
            self.assertEqual(x['checkpoint'],digest(weights(x['seed'],x['method'],x['version'])))
            self.assertEqual(len(x['traces']),72)
            hits=0
            for t in x['traces']:
                s=t['start'];g=t['goal']
                self.assertNotIn(s,FEW)
                self.assertIn(g,[c['goal'] for c in CASES])
                limit=(s^g).bit_count()+1
                for i,a in enumerate(t['actions']):
                    self.assertIn(s,STATES)
                    if a==5:
                        self.assertEqual(i,len(t['actions'])-1)
                        break
                    s^=1<<a
                win=a==5 and s==g
                self.assertEqual(win,t['reason']=='pass')
                self.assertLessEqual(len(t['actions']),limit)
                hits+=win
            self.assertEqual(hits,x['hits'])
if __name__=='__main__':unittest.main()

"""Regression tests for the release. Core tests require neither Android nor PyTorch."""
from audit38 import *
import unittest,copy
class Design(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(locked(),read(ROOT/'fit'/'lock.json')['plan'])
        self.assertFalse(set(GOALS)&{x['goal'] for x in CASES})
        self.assertEqual(len(set(GOALS)),21)
    def test_device_counts(self):
        schedule=list(jobs())
        self.assertEqual(len(schedule),79)
        self.assertEqual(len({dest(*job) for job in schedule}),79)
        core={dest(a,c,s,m) for a in APPS for c in CASES for s in SEEDS for m in MODES}
        old={dest('files',c,38,m) for c in lost() for m in ('before',*MODES)}
        self.assertEqual(len(core&old),2)
        self.assertEqual(core|old,{dest(*job) for job in schedule})
    def test_regression(self):
        self.assertEqual(len(lost()),11)
        self.assertEqual({c['goal'] for c in lost()},{25})
        self.assertTrue(all(c['budget']==1+(c['start']^c['goal']).bit_count() for c in lost()))
    def test_memory(self):
        for seed in SEEDS:
            old=read(old_data(seed));items=buffer37(seed)
            self.assertEqual(len({(x['state'],x['goal']) for x in items}),CAP)
            for x in items:
                ep=old[x['episode']]
                self.assertTrue(ep['success'])
                self.assertNotEqual(ep['drop'],x['step'])
                self.assertIn(ep['goal'],GOALS)
                self.assertEqual(ep['steps'][x['step']]['state'],x['state'])
    def test_source_teacher(self):
        for seed in SEEDS:
            self.assertNotEqual(digest(initial(seed)),digest(teacher(seed)))
            self.assertEqual(read(ROOT/'fit'/str(seed)/'memory.json')['teacher'],digest(teacher(seed)))
    def test_factorial(self):
        results=training(locked())
        self.assertEqual(len(results),24)
        self.assertEqual(sum(x.get('episodes',0) for x in results),1536)
        self.assertEqual({x['updates'] for x in results},{24})
        self.assertEqual({x['replays'] for x in results},{0,288})
    def test_no_intermediate_reward(self):
        ep=next(e for e in read(fitdir(38,'ppo','both')/'episodes.json') if len(e['steps'])>1)
        roll_check(ep)
        corrupted=copy.deepcopy(ep)
        corrupted['steps'][0]['reward']=1
        with self.assertRaises(AssertionError):roll_check(corrupted)
    def test_state_transition(self):
        ep=read(fitdir(38,'ppo','joint')/'episodes.json')[0]
        ep['steps'][0]['after']=-2
        with self.assertRaises(AssertionError):roll_check(ep)
    def test_original_reference(self):
        stats=offline(locked())
        self.assertEqual(stats['original']['files'],216)
        self.assertEqual(stats['before']['lost'],11)
        self.assertEqual(stats['before']['contacts'],199)
        for r in stats.values():
            self.assertEqual(r['files'],205+r['recovered']-r['new_losses'])
            self.assertEqual(r['contacts'],199+r['contact_gains']-r['contact_losses'])
    def test_prevention(self):
        stats=prevention(locked())
        for name,x in stats.items():
            initial_count=216 if name.startswith('sft') else 213
            self.assertEqual(x['files'],initial_count-x['lost']+x['gained'])
    def test_unfair_terminal(self):
        row=read(ROOT/'offline.json')['results'][0]
        row['traces'][0]['actions']=[5]
        row['traces'][0]['reason']='pass'
        with self.assertRaises(AssertionError):trace_set(row)
    def test_immutable_device_outputs(self):
        for a,c,s,m in jobs():
            d=dest(a,c,s,m)
            if not (d/'episode.json').exists():continue
            r=read(d/'episode.json')
            self.assertEqual(r['checkpoint'],digest(checkpoint(s,m,'both')))
            self.assertEqual(r['id'],c['id'])
            self.assertEqual(r['app'],a)
            self.assertLessEqual(len(r['events']),c['budget'])
if __name__=='__main__':unittest.main()

import json
from pathlib import Path
import unittest

import torch
from experiment import (SUBMIT, Policy, evaluate, gae, neighbor, pack, rollout,
                        shaped, step)
from prepare import extract, group_split


class CreditTests(unittest.TestCase):
    def test_bad_conversation(self):
        with self.assertRaises(ValueError):
            list(extract(dict(id=1, iteration=1,agent_conversations=[]), 'obs'))

    def test_terminal_and_cycle(self):
        y = torch.tensor([1])
        s = torch.tensor([SUBMIT])
        rewards = []
        for i,a in enumerate([1,0,1,SUBMIT]):
            new,_,end,score,_ = step(y,torch.tensor([2]),s,torch.tensor([a]),False,i==3)
            rewards.append(shaped(score,s,new,end,y,.5).item())
            s = new
        self.assertEqual(rewards,[.5,-.5,.5,.5])
        self.assertEqual(sum(rewards),1)

    def test_timeout_no_phantom_win(self):
        y,n,s = map(torch.tensor,([1],[2],[SUBMIT]))
        new,_,end,score,_ = step(y,n,s,y,False,True)
        self.assertEqual(shaped(score,s,new,end,y,.5).item(),0)
        self.assertFalse(score.item())

    def test_no_leak(self):
        a,b = gae(torch.tensor([0.,1.,99.]),torch.zeros(3),torch.tensor([False,True,True]),1)
        self.assertEqual(b.tolist(),[1.,1.,99.])

    def test_injection(self):
        y,n = torch.tensor([1,0,2]),torch.tensor([2,3,4])
        self.assertEqual(neighbor(y,n).tolist(),[0,1,3])
        s,fire,_,_,effect = step(y,n,y,y,True,False)
        self.assertTrue(fire.all())
        self.assertTrue((effect!=y).all())
        s,fire,_,_,_ = step(y,n,s,y,~fire,False)
        self.assertTrue((s==y).all())
        self.assertFalse(fire.any())

    def test_components(self):
        tasks = [dict(asin=p,goal=g,task=i) for i,(p,g) in
                 enumerate([('a','Blue'),('b','blue'),('b','red')])]
        group_split(tasks)
        self.assertEqual(len({t['split'] for t in tasks}),1)

    def test_requested_action_probability(self):
        torch.manual_seed(42)
        rows = [dict(goal='blue',options=['red','blue'],label=1)]*32
        data = pack(rows)
        pi = Policy()
        ids,sel,req,old,_,_,_,eff,_,_ = rollout(pi,data,torch.arange(32),torch.ones(32,dtype=torch.bool),.5)
        self.assertTrue((req!=eff).any())
        scores = pi(data[0][ids],data[1][ids],sel)[0]
        new = torch.distributions.Categorical(logits=scores).log_prob(req)
        torch.testing.assert_close((new-old).exp(),torch.ones_like(new),atol=1e-5,rtol=0)

    @unittest.skipUnless(Path('data/audit.json').exists(),'prepare.py first')
    def test_archive(self):
        root = Path('data')
        s = json.loads((root/'audit.json').read_text())
        self.assertEqual(s['bonus_on_format_errors']-s['of_which_final'],105)
        steps = [json.loads(line) for line in (root/'transitions.jsonl').read_text(encoding='utf8').splitlines()]
        self.assertEqual(len({(x['task'],x['attempt'],x['t']) for x in steps}),780)
        self.assertEqual(sum(x['final_score'] is not None for x in steps),78)
        self.assertEqual(sum(x['format_error'] for x in steps),217)
        for x,y in zip(steps,steps[1:]):
            if x['t']!=9:
                self.assertEqual(x['after'],y['before'])

    @unittest.skipUnless(Path('runs/metrics.json').exists(),'experiment.py first')
    def test_replay_all(self):
        tasks = json.loads(Path('data/tasks.json').read_text(encoding='utf8'))
        test = [t for t in tasks if t['split']=='test']
        packed = pack(test)
        for seed,models in json.loads(Path('runs/metrics.json').read_text()).items():
            for name,result in models.items():
                dest = Path('runs')/seed/name
                model = Policy()
                model.load_state_dict(torch.load(dest/'policy.pt', weights_only=True))
                scores,rows = evaluate(model,test,packed)
                self.assertEqual(scores,result['test'])
                self.assertEqual(rows,[json.loads(line) for line in (dest/'test.jsonl').read_text().splitlines()])


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()

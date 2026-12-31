import unittest
from screen36 import *
from metrics36 import *
class Tests(unittest.TestCase):
    def test_matching(self):
        p=locked()
        cases=list(schedule(p))
        self.assertEqual(len(cases),72)
        self.assertEqual(len({location(*t) for t in cases}),72)
        self.assertEqual(len(set(p['checkpoints'].values())),6)
        self.assertEqual(len({c['height'] for c in p['cases']}),5)
        for c in p['cases']:
            self.assertEqual(len({s for s,n in c['menus']}),len(c['menus']))
            self.assertEqual(sorted((k,m) for x,k,m in cases if x==c),
                [('clean','ppo'),('clean','sft'),('stress','ppo'),('stress','sft')])
    def test_budget(self):
        for c in locked()['cases']:
            prev=''
            need=1
            for g in c['goals']:
                while not g.startswith(prev):prev=prev[:-1];need+=1
                need+=len(g)-len(prev)+1
                prev=g
                self.assertTrue(int(g[-2:])<60 and int(g[-4:-2])<60)
            self.assertEqual(need,c['minimum'])
            used=need+len(c['menus'])+sum({'replace':2,'drop':1,'double':1,'overwrite':3}[k] for _,_,k in c['errors'])
            self.assertIn(c['budget']-used,[0,1,2])
    def test_pixels(self):
        for h in {t[1] for t in TASKS}:
            for k,s in [('home',None),('blank',''),('menu','MENU')]:
                with Image.open(ROOT36/'layout'/str(h)/(k+'.png')) as im:
                    self.assertEqual(state(im),s)
    def test_requests(self):
        for c in locked()['cases']:
            b=geometry(c['height'])
            for stage,pos,kind in c['errors']:
                g=c['goals'][stage]
                p=center(b[g[pos-1]])
                taps,f=perturb(c,stage,g[:pos-1],p,b,set())
                self.assertEqual(f['kind'],kind)
                self.assertEqual(f['expect'],g[:pos-1]+''.join(hit(b,x) for x in taps))
                self.assertEqual(perturb(c,stage,g[:pos-1],p,b,{(stage,pos)}),([p],None))
                self.assertEqual(perturb(c,stage,g[:pos-1],[0,0],b,set()),([[0,0]],None))
    def test_conditional_menu(self):
        for c in locked()['cases']:
            for s,n in c['menus']:
                obs=c['goals'][s][:n]
                self.assertEqual(menu_due(c,s,obs,set()),n)
                self.assertIsNone(menu_due(c,s,obs,{s}))
                self.assertIsNone(menu_due(c,s,'MENU',set()))
    def test_no_false_pass(self):
        c=locked()['cases'][0]
        r=dict(id=c['id'],seed=c['seed'],method='sft',condition='stress',events=[],success=True,stop='pass',grades=[])
        self.assertFalse(evaluate(r,c)['passed'])
    def test_repair_proof(self):
        c=locked()['cases'][0]
        ev=[dict(stage=0,visible=v,point=None,menu=None,skill=k,fault=None) for v,k in [('3','2'),('33','erase'),('3','2')]]
        ev[0]['fault']=dict(kind='replace',pos=2,expect='33')
        r=dict(events=ev,end='32')
        self.assertEqual(evidence(r,c)[0]['moves'],2)
        r['end']='3'
        self.assertIsNone(evidence(r,c)[0]['moves'])
        ev[1]['visible']='32'
        self.assertFalse(evidence(r,c)[0]['confirmed'])
    def test_menu_cost(self):
        r=dict(events=[dict(stage=1,visible='MENU',menu=3,skill='back',fault=None)],end='324')
        c=locked()['cases'][0]
        self.assertEqual(evidence(r,c)[0]['moves'],1)
        r['end']=''
        self.assertIsNone(evidence(r,c)[0]['moves'])
    def test_pairs(self):
        rows=[dict(id='a',seed=35,method=m,condition='stress',height=2160,cost=5,reason='pass',proof=[],planned=0,
                   misses=[],passed=m=='sft',completed=m=='sft') for m in METHODS]
        self.assertEqual(summary(rows)['stress']['pairs'],{'sft':1})
if __name__=='__main__':unittest.main()

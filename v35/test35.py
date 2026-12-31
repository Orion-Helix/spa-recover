import unittest
from observe import *
from faults import *
def action(s,key,f=None):return dict(visible=s,skill=key,fault=f)
class FaultTests(unittest.TestCase):
    def test_calibration(self):
        obs=catalog()
        self.assertEqual(obs['blank'],'')
        self.assertEqual(obs['return12'],'12')
        self.assertIsNone(obs['watch12'])
    def test_no_spurious_trigger(self):
        c=plan['cases'][0]
        self.assertIsNone(intervention(c,'2',center(HIT['1']),set())[1])
        self.assertIsNone(intervention(c,'',center(HIT['3']),set())[1])
        self.assertIsNone(intervention(c,'2',center(HIT['3']),{2})[1])
    def test_interventions(self):
        for c in plan['cases']:
            g=c['digits']
            for k,kind in c['faults']:
                pt=center(HIT[g[k-1]])
                taps,f=intervention(c,g[:k-1],pt,set())
                self.assertEqual(kind,f['kind'])
                self.assertEqual(len(taps),{'drop':0,'replace':1,'double':2,'switch':2,'overwrite':2}[kind])
                self.assertTrue(all(66<=p[1]<2044 for p in taps))
    def test_blind_repeat(self):
        f={'position':2,'kind':'replace','expected':'24'}
        e=[action('2','3',f),action('24','3'),action('243','finish')]
        a=assess(e,'2351')[0]
        self.assertFalse(a['appropriate']);self.assertIsNone(a['restored'])
    def test_restored(self):
        f={'position':2,'kind':'replace','expected':'24'}
        e=[action('2','3',f),action('24','erase'),action('2','3'),action('23','5')]
        self.assertEqual(assess(e,'2351')[0]['recovery_actions'],2)
    def test_no_false_recovery(self):
        f={'position':2,'kind':'switch','expected':None}
        e=[action('1','8',f),action('18','2')]
        self.assertFalse(assess(e,'1826')[0]['verified'])
    def test_goal_separation(self):
        self.assertFalse(set(plan['train_goals'])&{r['digits'] for r in plan['cases']})
        self.assertTrue(all(len(c['digits'])<=6 and int(c['digits'][-2:])<60 for c in plan['cases']))
if __name__=='__main__':unittest.main()

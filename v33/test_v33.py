"""Small dependency-light MDP tests. Run from the project root."""
import unittest
from scenes import *
class MDP(unittest.TestCase):
    def setUp(self):
        self.r=groups(True)['new'][0]
    def point(self,key):
        a,b,c,d=self.r['boxes'][key]
        return [(a+c)//2,(b+d)//2]
    def test_disabled(self):
        self.assertEqual(transition(self.r,0,350,self.point('add'),True),(0,False,False))
    def test_fault(self):
        self.assertEqual(transition(self.r,0,350,self.point('option-350'),True),(500,False,True))
        self.assertEqual(transition(self.r,500,350,self.point('option-350'),False),(350,False,False))
    def test_wrong_submit(self):
        self.assertEqual(transition(self.r,500,350,self.point('add'),False),(500,True,False))
    def test_miss(self):
        self.assertEqual(transition(self.r,350,350,[10,500],True),(350,False,False))
    def test_pair(self):
        res=evaluate([self.r],[self.point(target(s,g)) for _,s,g in prompts([self.r])])
        self.assertEqual(res['metrics']['paired'],2)
        self.assertEqual(res['metrics']['immediate'],2)
    def test_failure(self):
        res=evaluate([self.r],[[10,500]]*6)
        self.assertEqual(res['metrics']['paired'],0)
        self.assertEqual(res['metrics']['triggered'],0)
        self.assertTrue(all(len(r['trace'])==4 for r in res['episodes']))
if __name__=='__main__':unittest.main()

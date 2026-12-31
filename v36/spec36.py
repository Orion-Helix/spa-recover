"""Paired evaluation protocol. Test scripts never update the six policies."""
import sys,random
sys.path.insert(0,'v35')
from core35 import readj,writej,sha,Path,center,inside,other
ROOT36=Path('runs/v36')
SEEDS=(35,36,37)
METHODS=('sft','ppo')
# name,height,goals,edits (stage,position,kind),number of popups,remaining slack
TASKS=[
 ('reference',2400,['3256','3241'],[(0,2,'replace')],1,2),
 ('compact',2160,['2148','2143','2150'],[(0,3,'double'),(1,4,'drop')],2,1),
 ('short',1920,['3205','3217'],[(0,2,'overwrite'),(1,4,'replace')],2,1),
 ('tall',2688,['10342','10349','10351'],[(0,1,'drop'),(1,5,'replace')],2,2),
 ('dense',1800,['15436','15427'],[(0,3,'replace'),(1,5,'double')],2,0),
 ('contact',2160,['146','158','159'],[(0,1,'replace'),(1,3,'drop')],2,1)]
def common(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n
def checkpoint(seed,m):
    return Path('runs/v35')/str(seed)/m/'policy.safetensors'
def build():
    cases=[]
    for j,(key,h,goals,edits,count,slack) in enumerate(TASKS):
        prev=['']+goals[:-1]
        need=1+sum(1+len(a)+len(b)-2*common(a,b) for a,b in zip(prev,goals))
        extra=sum({'replace':2,'double':1,'drop':1,'overwrite':3}[k] for _,_,k in edits)
        for seed in SEEDS:
            rng=random.Random(360000+100*j+seed)
            # A random nonempty correct prefix in each sampled stage. May coincide with the last digit.
            menus=sorted([[s,rng.randint(common(prev[s],goals[s])+1,len(goals[s]))]
                         for s in rng.sample(range(len(goals)),count)])
            case=dict(id=key,seed=seed,height=h,goals=goals,errors=[list(e) for e in edits],menus=menus,
                      minimum=need,budget=need+extra+count+slack)
            if key=='contact':case.update(name='Tara',number='2025550146')
            cases.append(case)
    return dict(checkpoints={f'{s}/{m}':sha(checkpoint(s,m)) for s in SEEDS for m in METHODS},cases=cases)
def schedule(plan):
    for j,c in enumerate(plan['cases']):
        for k,cond in enumerate(('clean','stress')[::(-1)**j]):
            for m in METHODS[::(-1)**(j+k)]:yield c,cond,m
def location(case,cond,m):
    return ROOT36/'live'/case['id']/str(case['seed'])/cond/m
def locked():
    p=readj(ROOT36/'plan.json')
    assert p==build()
    return p
def geometry(h):
    b=readj(ROOT36/'layout'/str(h)/'boxes.json')
    b['timer']=[487,b['watch'][1],731,b['watch'][3]]
    return b
def hit(b,p):
    return next((k for k,v in b.items() if inside(p,v)),'miss')
def perturb(c,s,obs,p,b,used):
    g=c['goals'][s]
    for stage,pos,kind in c['errors']:
        if s==stage and (s,pos) not in used and obs==g[:pos-1] and hit(b,p)==g[pos-1]:
            bad=other(g[pos-1]);w=center(b[bad])
            xs,added={'double':([p,p],g[pos-1]*2),'drop':([],''),'replace':([w],bad),'overwrite':([w,w],bad*2)}[kind]
            return xs,dict(stage=s,pos=pos,kind=kind,expect=(obs+added).lstrip('0'))
    return [p],None
def menu_due(c,s,obs,seen):
    return next((n for i,n in c['menus'] if i==s and i not in seen and obs==c['goals'][i][:n]),None)
if __name__=='__main__':
    if (ROOT36/'plan.json').exists():locked()
    else:writej(ROOT36/'plan.json',build())
    print(len(list(schedule(locked()))),'episodes')

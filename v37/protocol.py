from pathlib import Path
import hashlib,json
ROOT=Path('runs/v37')
APPS=('files','contacts')
def write37(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read37(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def screen(app,s):return ROOT/'bank'/app/f'{s:02}.png'
def bits(s):return [i for i in range(5) if s&(1<<i)]
def centers(app):
    return [[(l+r)//2,(t+b)//2] for l,t,r,b in boxes(app)]
def boxes(app):return read37(ROOT/'bank'/app/'layout.json')['boxes']
SEEDS=[37,38,39]
MODES=['sft','ppo']
DOMAINS={'source':('files','base'),'transfer':('contacts','base'),'adapt':('contacts','few')}
STATES=[i for i in range(1,32) if i.bit_count()<=3]
# Drop is the zero-based ordinal of the request, not a step hint to the agent.
CASES=[dict(id=k,start=s,goal=g,drop=d,budget=(s^g).bit_count()+1+int(d>=0))
       for k,s,g,d in [('singleton',1,6,-1),('full',7,25,-1),('swap',3,28,1),('retry',24,5,2)]]
GOALS=[g for g in STATES if g not in [c['goal'] for c in CASES]]
FEW=[2,4,8,11,17,22]
def schedule():
    for j,(group,(app,version)) in enumerate(DOMAINS.items()):
        for k,c in enumerate(CASES):
            for seed in SEEDS:
                for method in MODES[::(-1)**(j+k+seed)]:yield group,app,version,c,seed,method
def folder(group,c,seed,m):return ROOT/'live'/group/c['id']/str(seed)/m
def weights(seed,m,version):return ROOT/'fit'/str(seed)/m/(version+'.safetensors')
def plan37():
    return dict(seeds=SEEDS,cases=CASES,domains={k:list(v) for k,v in DOMAINS.items()},train_goals=GOALS,
       calibration=FEW,capacity=3,warm=96,updates=48,few_updates=24,rollouts=8*32,
       reward='0 on intermediate steps, +1 only for exact STOP, -1 on all other terminal outcomes',
       inputs={a:[digest(screen(a,i)) for i in range(1,32)]+[digest(ROOT/'bank'/a/'layout.json')] for a in APPS})
def lock():
    p=ROOT/'plan.json'
    assert read37(p)==plan37()
    return digest(p)
if __name__=='__main__':
    if not (ROOT/'plan.json').exists():write37(ROOT/'plan.json',plan37())
    print(lock())

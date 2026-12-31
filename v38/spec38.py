"""Fixed factorial design and pre-registered real-device regression cases."""
import sys,random
from pathlib import Path
sys.path.insert(0,'v37')
from protocol import (APPS,STATES,SEEDS,GOALS,MODES,FEW,CASES,read37 as read,write37 as save,
                      ROOT as PRIOR,digest,weights,lock,bits,screen)
ROOT=Path('runs/v38')
ARMS=['new','replay','joint','both']
N=24
CAP=128
def initial(seed):return weights(seed,'sft','few')
def teacher(seed):return weights(seed,'sft','base')
def old_data(seed):return weights(seed,'ppo','base').parent/'rollouts.json'
def fitdir(seed,method,arm):return ROOT/'fit'/str(seed)/method/arm
def checkpoint(seed,method,arm):
    return initial(seed) if method=='before' else fitdir(seed,method,arm)/'policy.safetensors'
def lost():
    rows=read(PRIOR/'diagnostic.json')
    def entries(v):
        r=next(x for x in rows if x['app']=='files' and x['method']=='sft' and x['seed']==38 and x['version']==v)
        return {(t['start'],t['goal']) for t in r['traces'] if t['reason']=='pass'}
    cases=[]
    for s,g in sorted(entries('base')-entries('few')):
        c=next((x for x in CASES if (x['start'],x['goal'],x['drop'])==(s,g,-1)),None)
        cases.append(c or dict(id=f'old_{s}_{g}',start=s,goal=g,drop=-1,budget=(s^g).bit_count()+1))
    assert len(cases)==11
    return cases
def jobs():
    # Reuse the single overlapping case for the two metrics. Never execute the same trial twice.
    for i,app in enumerate(APPS):
        for j,c in enumerate(CASES):
            for seed in SEEDS:
                for m in MODES[::(-1)**(i+j+seed)]:yield app,c,seed,m
    for j,c in enumerate(lost()):
        for m in (['before'] if c in CASES else ['before','sft','ppo'][j%3:]+['before','sft','ppo'][:j%3]):
            yield 'files',c,38,m
def dest(app,c,seed,m):return ROOT/'live'/app/c['id']/str(seed)/m
def buffer37(seed):
    episodes=read(old_data(seed));seen={}
    for i,ep in enumerate(episodes):
        if not ep['success']:continue
        for t,e in enumerate(ep['steps']):
            if t==ep['drop']:continue
            seen.setdefault((e['state'],ep['goal']),dict(episode=i,step=t,state=e['state'],goal=ep['goal'],action=e['action']))
    return random.Random(seed+3800).sample(list(seen.values()),CAP)
def protocol():
    return dict(prior=lock(),seeds=SEEDS,arms=ARMS,methods=MODES,updates=N,goals=GOALS,capacity=CAP,
      train_states=STATES,device_arm='both',cases=CASES,failures=lost(),trial_count=len(list(jobs())),
      config=dict(ppo_batches=4,rollouts_per_batch=32,epochs=3,minibatches=2,source_fraction=.5,
          replay_per_update=12,replay_kl=.7,reference_kl=.05,sft_batch=32),
      sources={p.as_posix():digest(p) for s in SEEDS for p in [initial(s),teacher(s),old_data(s),PRIOR/'diagnostic.json']})
def locked():
    p=ROOT/'plan.json'
    assert read(p)==protocol()
    return digest(p)
if __name__=='__main__':
    if not (ROOT/'plan.json').exists():save(ROOT/'plan.json',protocol())
    print(locked(),len(list(jobs())))
    for s in SEEDS:print(s,len(buffer37(s)))

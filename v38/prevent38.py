"""Separate six-screen prevention ablation. All branches here use supervised adaptation."""
from spec38 import *
from fit37 import Encoder,Planner,bank37,optimizer,snapshot,revision,update,table,labels,torch
from diagnose37 import path_result
from train38 import mixed
import argparse
OUT=ROOT/'prevention'
def stream(seed):
    # Exact contact pairs, including their order, from fit37.supervise(..., mode='few').
    rng=random.Random(10*seed+2);src=random.Random(seed+870);mem=random.Random(seed+3900)
    for t in range(24):
        target=[];old=[]
        for j in range(24):
            g=rng.choice(FEW)
            s=g if j<4 else rng.choice([x for x in FEW if x!=g])
            target.append(('contacts',s,g))
            y=src.choice(GOALS)
            x=y if j<4 else src.choice([q for q in STATES if q!=y])
            old.append(('files',x,y))
        yield target,old,mem.sample(range(CAP),12)
def fit(m,bank,seed,branch,arm,soft):
    m.restore(weights(seed,branch,'base'))
    memory=buffer37(seed);opt=optimizer(m,'few');start=snapshot(m)
    log=[]
    for contacts,old,ids in stream(seed):
        if arm not in ('replay','both'):ids=[]
        if arm not in ('joint','both'):old=[]
        examples=contacts+old
        lp,_,kd=mixed(m,bank,examples,ids,memory,soft)
        good=torch.tensor([[float(i in labels(s,g)) for i in range(6)] for a,s,g in examples],device='cuda')
        ce=-(lp*good/good.sum(1,keepdim=True)).sum(1).mean()
        loss=ce+.7*kd
        norm,grad=update(m,opt,loss)
        log.append(dict(loss=loss.item(),grad=grad,examples=examples,replay=ids,kd=kd.item()))
    delta=revision(m,start)
    assert delta>0
    p=OUT/str(seed)/branch/arm/'policy.safetensors'
    m.dump(p)
    save(p.with_suffix('.json'),dict(start=digest(weights(seed,branch,'base')),final=digest(p),delta=delta,steps=log))
    return p
@torch.no_grad()
def test(m,b):
    pairs=[(s,c['goal']) for s in STATES for c in CASES]
    lp,_=table(m,b,pairs)
    policy=dict(zip(pairs,lp.argmax(1).tolist()))
    rows=[]
    for s,g in pairs:
        if s not in FEW and s!=g:
            seq,why=path_result(policy,s,g)
            rows.append(dict(start=s,goal=g,actions=seq,reason=why))
    return rows
def main():
    key=locked()
    records=read(PRIOR/'diagnostic.json')
    enc=Encoder();m=Planner(enc)
    banks={a:bank37(enc,a,STATES) for a in APPS}
    bank={(a,s):v for a in APPS for s,v in banks[a].items() if a=='files' or s in FEW}
    results=[]
    for seed in SEEDS:
        memory=buffer37(seed)
        for branch in MODES:
            m.restore(weights(seed,branch,'base'))
            soft,_=table(m,banks['files'],[(x['state'],x['goal']) for x in memory])
            save(OUT/str(seed)/branch/'teacher.json',soft.tolist())
            for arm in ARMS:
                p=fit(m,bank,seed,branch,arm,soft)
                hits=[]
                for a in APPS:
                    traces=test(m,banks[a])
                    ref=next(x for x in records if (x['seed'],x['app'],x['method'],x['version'])==(seed,a,branch,'few'))
                    n=sum(t['reason']=='pass' for t in traces)
                    hits.append(n)
                    results.append(dict(seed=seed,method=branch,arm=arm,app=a,hash=digest(p),
                           traces=traces,hits=n,replicated=traces==ref['traces'] if arm=='new' else None))
                print('six-frame',seed,branch,arm,hits,flush=True)
    save(OUT/'results.json',dict(plan=key,results=results))
if __name__=='__main__':main()

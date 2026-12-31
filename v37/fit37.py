"""Matched visual SFT and on-policy clipped PPO with terminal-only task rewards."""
from model37 import *
from ppo import gae
import random
def labels(s,g):
    if s==g:return [5]
    return [i for i in bits(s^g) if (s^(1<<i)) in STATES]
def optimizer(m,role):
    head,lr={'warm':(.004,.00010),'sft':(.0008,.000028),'ppo':(.00036,.000018),'few':(.0018,.000035)}[role]
    ps=m.params()
    return torch.optim.AdamW([dict(params=[p for n,p in ps.items() if n.startswith('tail.')],lr=lr),
             dict(params=[p for n,p in ps.items() if not n.startswith(('tail.','critic.'))],lr=head),
             dict(params=m.critic.parameters(),lr=.003)],weight_decay=.001)
def snapshot(m):return {n:t.detach().clone() for n,t in m.params().items() if n.startswith('tail.')}
def record(m,b,init,d,log):
    delta=revision(m,init)
    assert delta>0 and max(v['visual_grad'] for v in log)>0
    m.dump(d)
    write37(d.with_suffix('.json'),dict(delta=delta,steps=log,states=sorted(b)))
    print(d,round(delta,6),round(log[-1]['loss'],4),flush=True)
def supervise(m,b,seed,path,mode):
    rng=random.Random(10*seed+{'warm':0,'sft':1,'few':2}[mode])
    init=snapshot(m);opt=optimizer(m,mode);log=[]
    targets=FEW if mode=='few' else GOALS
    for step in range(plan37_cached[mode if mode!='sft' else 'updates'] if mode!='few' else plan37_cached['few_updates']):
        rows=[]
        for j in range(24):
            g=rng.choice(targets)
            s=g if j<4 else rng.choice([x for x in b if x!=g])
            rows.append((s,g))
        lp,_=m(b,rows)
        good=torch.tensor([[float(a in labels(s,g)) for a in range(6)] for s,g in rows],device='cuda')
        loss=-(lp*good/good.sum(1,keepdim=True)).sum(1).mean()
        norm,grad=update(m,opt,loss)
        log.append(dict(loss=loss.item(),visual_grad=grad,grad=norm))
    record(m,b,init,path,log)
@torch.no_grad()
def table(m,b,pairs):
    # Compute vision once per distinct frame and batch only the small comparison head.
    keys=list(b);lookup={k:i for i,k in enumerate(keys)}
    parts=[m.visual(join([b[k] for k in keys[i:i+12]])) for i in range(0,len(keys),12)]
    feats=tuple(torch.cat(t) for t in zip(*parts))
    slices=[]
    for start in range(0,len(pairs),64):
        rows=pairs[start:start+64]
        slices.append(m.decide(feats,[lookup[s] for s,g in rows],[lookup[g] for s,g in rows]))
    return tuple(torch.cat(x) for x in zip(*slices))
def roll(lp,val,rng,lookup):
    samples=torch.multinomial(lp.exp(),32*7,replacement=True).tolist()
    logs=lp.tolist();vs=val.tolist();eps=[]
    for i in range(32):
        goal=rng.choice(GOALS)
        s=rng.choice([q for q in STATES if q!=goal])
        drop=rng.randrange((s^goal).bit_count()) if i%2 else -1
        budget=(s^goal).bit_count()+1+int(drop>=0)
        seq=[]
        for t in range(budget):
            j=lookup[s,goal]
            a=samples[j][7*i+t]
            nxt=s if a==5 or t==drop else s^(1<<a)
            success=a==5 and s==goal
            done=a==5 or nxt not in STATES or t+1==budget
            seq.append(dict(state=s,action=a,after=nxt,old=logs[j][a],value=vs[j],
                         reward=(1 if success else -1) if done else 0))
            s=nxt
            if done:break
        advantages=gae([e['reward'] for e in seq],[e['value'] for e in seq])
        for e,v in zip(seq,advantages):e.update(adv=v,ret=e['value']+v)
        eps.append(dict(goal=goal,drop=drop,budget=budget,steps=seq,success=success))
    return eps
def train_ppo(m,b,seed,path):
    rng=random.Random(1000+seed);torch.manual_seed(1000+seed)
    opt=optimizer(m,'ppo');init=snapshot(m);log=[];episodes=[]
    pairs=[(s,g) for s in STATES for g in GOALS]
    lookup={p:i for i,p in enumerate(pairs)}
    ref,_=table(m,b,pairs)
    for batch in range(8):
        lp,v=table(m,b,pairs)
        eps=roll(lp,v,rng,lookup);episodes+=eps
        rows=[(e['state'],ep['goal']) for ep in eps for e in ep['steps']]
        seq=[e for ep in eps for e in ep['steps']]
        def col(k):return torch.tensor([e[k] for e in seq],device='cuda')
        adv,old,act,ret=map(col,['adv','old','action','ret'])
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        ids=[lookup[p] for p in rows]
        with torch.no_grad():
            before,_=m(b,rows)
            err=float((before[range(len(seq)),act]-old).abs().max())
            assert err<.025,err
        for epoch in range(3):
            perm=list(range(len(seq)));rng.shuffle(perm)
            for idx in (perm[::2],perm[1::2]):
                dist,value=m(b,[rows[i] for i in idx])
                ratio=(dist[range(len(idx)),act[idx]]-old[idx]).exp()
                pg=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                kl=(dist.exp()*(dist-ref[[ids[i] for i in idx]])).sum(-1).mean()
                vf=F.mse_loss(value,ret[idx])
                loss=pg+.5*vf+.05*kl
                norm,grad=update(m,opt,loss)
                log.append(dict(batch=batch,epoch=epoch,loss=loss.item(),visual_grad=grad,old_error=err,
                                kl=kl.item(),value_loss=vf.item(),clip=float(((ratio-1).abs()>.2).float().mean())))
        print(seed,batch,sum(ep['success'] for ep in eps),len(seq),flush=True)
    record(m,b,init,path,log)
    write37(path.parent/'rollouts.json',episodes)
def main():
    global plan37_cached
    key=lock();plan37_cached=read37(ROOT/'plan.json')
    enc=Encoder();b=bank37(enc,'files',STATES);few=bank37(enc,'contacts',FEW)
    for seed in SEEDS:
        enc.reset();torch.manual_seed(seed);m=Planner(enc)
        warm=weights(seed,'warm','base')
        supervise(m,b,seed,warm,'warm')
        for method in MODES:
            m.restore(warm)
            dest=weights(seed,method,'base')
            if method=='sft':supervise(m,b,seed,dest,'sft')
            else:train_ppo(m,b,seed,dest)
            supervise(m,few,seed,weights(seed,method,'few'),'few')
    write37(ROOT/'fit'/'lock.json',dict(plan=key,models={p.as_posix():digest(p) for p in sorted((ROOT/'fit').rglob('*.safetensors'))}))
if __name__=='__main__':main()

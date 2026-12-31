"""Continual learning on real frames. Only fresh trajectories enter the PPO ratio."""
from spec38 import *
from fit37 import Encoder,Planner,torch,F,bank37,optimizer,snapshot,revision,update,table,labels,gae
import argparse

def pairs(rows):
    return [((a,s),(a,g)) for a,s,g in rows]
def task(j,joint):
    return 'files' if joint and j%4>=2 else 'contacts'
def replay_loss(student,expert):
    return (expert.exp()*(expert-student)).sum(-1).mean()
def mixed(model,bank,rows,ids,buffer,soft):
    old=[('files',buffer[i]['state'],buffer[i]['goal']) for i in ids]
    lp,v=model(bank,pairs(rows+old))
    n=len(rows)
    kd=replay_loss(lp[n:],soft[ids]) if ids else lp.new_zeros(())
    return lp[:n],v[:n],kd

def supervised(model,bank,seed,joint,step):
    rng=random.Random(seed+1200)
    for t in range(N):
        rows=[]
        for i in range(32):
            g=rng.choice(GOALS)
            s=g if i<4 else rng.choice([x for x in STATES if x!=g])
            rows.append((task(i,joint),s,g))
        def objective(lp,v):
            good=torch.tensor([[float(a in labels(s,g)) for a in range(6)] for _,s,g in rows],device='cuda')
            return -(lp*good/good.sum(1,keepdim=True)).sum(1).mean()
        step(rows,objective,examples=rows)

def collect(lp,values,lookup,rng,joint):
    samples=torch.multinomial(lp.exp(),224,replacement=True).tolist()
    logs=lp.tolist();vs=values.tolist()
    batch=[]
    for i in range(32):
        app=task(i,joint);goal=rng.choice(GOALS)
        s=rng.choice([x for x in STATES if x!=goal])
        drop=rng.randrange((s^goal).bit_count()) if i%2 else -1
        budget=(s^goal).bit_count()+1+int(drop>=0)
        seq=[]
        for t in range(budget):
            j=lookup[app,s,goal];a=samples[j][7*i+t]
            nxt=s if a==5 or t==drop else s^(1<<a)
            win=a==5 and s==goal
            end=a==5 or nxt not in STATES or t+1==budget
            seq.append(dict(state=s,action=a,after=nxt,old=logs[j][a],value=vs[j],
                            reward=(1 if win else -1) if end else 0))
            s=nxt
            if end:break
        advantages=gae([e['reward'] for e in seq],[e['value'] for e in seq])
        for e,u in zip(seq,advantages):e.update(adv=u,ret=u+e['value'])
        batch.append(dict(app=app,goal=goal,drop=drop,budget=budget,steps=seq,win=win))
    return batch

def ppo(model,bank,seed,joint,step):
    rng=random.Random(seed+1800);torch.manual_seed(seed+1800)
    rows=[(a,s,g) for a in APPS for s in STATES for g in GOALS]
    lookup={p:i for i,p in enumerate(rows)}
    ref,_=table(model,bank,pairs(rows))
    episodes=[]
    for b in range(4):
        lp,val=table(model,bank,pairs(rows))
        eps=collect(lp,val,lookup,rng,joint)
        episodes.extend(eps)
        items=[(ep['app'],e['state'],ep['goal']) for ep in eps for e in ep['steps']]
        seq=[e for ep in eps for e in ep['steps']]
        def col(key):return torch.tensor([e[key] for e in seq],device='cuda')
        old,act,adv,ret=map(col,['old','action','adv','ret'])
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        with torch.no_grad():
            before=model(bank,pairs(items))[0]
            err=float((before[range(len(seq)),act]-old).abs().max())
            assert err<.025,err
        for epoch in range(3):
            perm=list(range(len(seq)));rng.shuffle(perm)
            for idx in (perm[::2],perm[1::2]):
                fresh=[items[j] for j in idx]
                def objective(dist,value):
                    ratio=(dist[range(len(idx)),act[idx]]-old[idx]).exp()
                    policy=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
                    kl=(dist.exp()*(dist-ref[[lookup[x] for x in fresh]])).sum(-1).mean()
                    return policy+.5*F.mse_loss(value,ret[idx])+.05*kl
                step(fresh,objective,batch=b,epoch=epoch,old_error=err,fresh_indices=idx)
    return episodes

def train(model,bank,seed,method,arm,buffer,soft,key):
    model.restore(initial(seed))
    start=snapshot(model);opt=optimizer(model,method)
    rng=random.Random(seed+3900);log=[]
    joint=arm in ('joint','both');replay=arm in ('replay','both')
    def step(rows,objective,**fields):
        ids=rng.sample(range(CAP),12) if replay else []
        lp,v,kd=mixed(model,bank,rows,ids,buffer,soft)
        loss=objective(lp,v)+.7*kd
        norm,grad=update(model,opt,loss)
        log.append(dict(**fields,loss=loss.item(),replay=ids,kd=kd.item(),grad=norm,visual_grad=grad))
    path=fitdir(seed,method,arm)
    if method=='sft':supervised(model,bank,seed,joint,step)
    else:save(path/'episodes.json',ppo(model,bank,seed,joint,step))
    delta=revision(model,start)
    assert delta>0 and len(log)==N and max(x['visual_grad'] for x in log)>0
    p=checkpoint(seed,method,arm);model.dump(p)
    save(path/'train.json',dict(seed=seed,method=method,arm=arm,plan=key,initial=digest(initial(seed)),
                       output=digest(p),updates=log,vision_delta=delta))
    print('trained',seed,method,arm,'visual delta',round(delta,6),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    key=locked()
    enc=Encoder()
    bank={(app,s):v for app in APPS for s,v in bank37(enc,app,STATES).items()}
    model=Planner(enc)
    for seed in SEEDS:
        model.restore(teacher(seed))
        buffer=buffer37(seed)
        soft,_=table(model,bank,pairs([('files',x['state'],x['goal']) for x in buffer]))
        save(ROOT/'fit'/str(seed)/'memory.json',dict(teacher=digest(teacher(seed)),examples=buffer,logp=soft.tolist()))
        for arm in ['both','new','replay','joint']:
            for method in MODES:
                log=fitdir(seed,method,arm)/'train.json'
                if log.exists():
                    if not args.resume:raise FileExistsError('Archive the previous fit or use --resume')
                    meta=read(log)
                    assert meta['plan']==key and meta['output']==digest(checkpoint(seed,method,arm))
                    continue
                train(model,bank,seed,method,arm,buffer,soft,key)
    save(ROOT/'fit'/'lock.json',dict(plan=key,models={p.as_posix():digest(p) for p in sorted((ROOT/'fit').rglob('*.safetensors'))}))
if __name__=='__main__':main()

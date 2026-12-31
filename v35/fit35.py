"""Shared warm start and equal update counts. PPO samples both its edit command and its tap."""
from policy35 import *
from fit import update,revision
from ppo import gae
import random
from collections import Counter
def teacher(s,g):
    if s is None:return 2
    if s==g:return 3
    return 0 if g.startswith(s) else 1
def examples():
    rows=[]
    for i,g in enumerate(plan['train_goals']):
        rows += [(k,g) for k in ['home','blank']+[g[:j] for j in range(1,5)]+
                 ['watch'+g[:2],g[:3]+g[2],g[:i%3]+other(g[i%3])]]
    return rows
def next_state(k,goal,key,fault):
    if k=='home':return 'blank' if key=='timer' else k
    if k.startswith('watch'):return k[5:] if key=='timer' else k
    s='' if k=='blank' else k
    if key=='erase':return s[:-1] or 'blank'
    if key=='watch':return 'watch'+s
    if not key.isdigit():return k
    if fault=='switch':return 'watch'+s
    if fault=='drop':return k
    if fault=='replace':key=other(key)
    if fault=='double':key+=key
    return (s+key).lstrip('0') or 'blank'
def optim(m,kind):
    a,b,c={'warm':(.00016,.0008,.012),'sft':(.000035,.00016,.003),'ppo':(.00002,.00008,.0015)}[kind]
    ps=m.params()
    return torch.optim.AdamW([dict(params=[p for n,p in ps.items() if n.startswith('tail.')],lr=a),
        dict(params=[p for n,p in ps.items() if n.startswith(('spatial.','maps.','embed.'))],lr=b),
        dict(params=m.recovery.parameters(),lr=c),dict(params=m.value.parameters(),lr=.006)],weight_decay=.001)
def forward(m,bank,obs,rows):
    return m(*make_batch([bank[k] for k,g in rows],[obs[k] for k,g in rows],[g for k,g in rows]))
@torch.no_grad()
def table(m,bank,obs,rows):
    groups=[forward(m,bank,obs,rows[i:i+12]) for i in range(0,len(rows),12)]
    return tuple(torch.cat(arr) for arr in zip(*groups))
def heatmaps():
    grid=torch.tensor([xy(i) for i in range(1008)],device='cuda')
    ans={}
    for key in list('0123456789')+['erase','timer']:
        c=torch.tensor(center(HIT[key]),device='cuda')
        std=27 if not key.isdigit() else 53
        ans[key]=(-.5*((grid-c)/std).square().sum(-1)).softmax(-1)
    return ans
def summary(m,bank,obs,rows):
    a,p,_=table(m,bank,obs,rows)
    stats=Counter()
    for j,(k,g) in enumerate(rows):
        idx=a[j].argmax().item()
        label=teacher(obs[k],g)
        stats['decisions']+=int(idx==label)
        stats['joint']+=int(idx==label and (idx==3 or decode(xy(p[j,idx].argmax().item()))==option(idx,obs[k],g)))
    return dict(stats,n=len(rows))
def snap_tail(m):return {n:p.detach().clone() for n,p in m.params().items() if n.startswith('tail.')}
def finish(m,bank,obs,rows,start,log,d):
    delta=revision(m,start)
    assert delta>0 and max(x['visual_grad'] for x in log)>0
    stats=summary(m,bank,obs,rows)
    m.dump(d/'policy.safetensors')
    writej(d/'train.json',dict(delta=delta,fit=stats,updates=log))
    print(d,stats,delta,flush=True)
def train_sft(m,bank,obs,rows,d,seed):
    rng=random.Random(seed+int(d.name=='sft'))
    opt=optim(m,d.name);hm=heatmaps();start=snap_tail(m);log=[]
    for step in range(plan['warm' if d.name=='warm' else 'updates']):
        items=rng.sample(rows,12)
        mode,lp,_=forward(m,bank,obs,items)
        y=[teacher(obs[k],g) for k,g in items]
        choice=F.nll_loss(mode,torch.tensor(y,device='cuda'))
        # On the keypad, retain the original digit skills while learning erase.
        actions=[];labels=[]
        for i,(k,g) in enumerate(items):
            s=obs[k]
            if s is None:
                actions.append(lp[i,2]);labels.append(hm['timer'])
            else:
                actions.extend([lp[i,0],lp[i,1]])
                labels.extend([hm[candidate(s,g)],hm['erase']])
        spatial=-(torch.stack(actions)*torch.stack(labels)).sum(-1).mean()
        loss=choice+spatial
        norm,grad=update(m,opt,loss)
        log.append(dict(step=step,choice=choice.item(),spatial=spatial.item(),visual_grad=grad))
    finish(m,bank,obs,rows,start,log,d)

@torch.no_grad()
def rollout(m,bank,obs,rows,rng):
    mode,lp,v=table(m,bank,obs,rows)
    a=torch.multinomial(mode.exp(),192,replacement=True).tolist()
    points=torch.multinomial(lp.flatten(0,1).exp(),192,replacement=True).view(len(rows),3,192).tolist()
    episodes=[];lookup={r:i for i,r in enumerate(rows)}
    for i in range(16):
        gi=rng.randrange(len(plan['train_goals']))
        g=plan['train_goals'][gi];typ=['clean','drop','replace','switch','double'][i%5]
        offset={'clean':-1,'replace':gi%3,'drop':rng.randrange(4),'switch':2,'double':2}[typ]
        k='home';fired=False;seq=[];win=False
        for t in range(12):
            j=lookup[k,g];u=i*12+t;act=a[j][u]
            ix=points[j][act][u] if act!=3 else 0
            pt=xy(ix) if act!=3 else None
            key=decode(pt) if pt else 'finish'
            inject=not fired and len(obs[k] or '')==offset and obs[k] is not None and key.isdigit() and key==g[offset]
            fired|=inject
            nxt=next_state(k,g,key,typ if inject else None)
            win=act==3 and k==g
            done=act==3 or t==11 or (nxt,g) not in lookup
            reward=(1. if win else -1.) if done else -.03
            old=float(mode[j,act])+(float(lp[j,act,ix]) if act!=3 else 0.)
            seq.append(dict(state=k,index=j,action=act,grid=ix,point=pt,key=key,injected=inject,after=nxt,
                            old=old,value=v[j].item(),reward=reward))
            k=nxt
            if done:break
        adv=gae([s['reward'] for s in seq],[s['value'] for s in seq])
        for s,u in zip(seq,adv):s.update(adv=u,ret=u+s['value'])
        episodes.append(dict(goal=g,type=typ,offset=offset,fired=fired,win=win,steps=seq))
    return episodes
def joint(mode,lp,acts,pts):
    j=torch.arange(len(acts),device='cuda')
    return mode[j,acts]+lp[j,acts.clamp(max=2),pts]*(acts!=3)
def train_ppo(m,bank,obs,rows,d,seed):
    rng=random.Random(seed+700);torch.manual_seed(seed+700)
    start=snap_tail(m);opt=optim(m,'ppo')
    ref_a,ref_p,_=table(m,bank,obs,rows)
    logs=[];episodes=[]
    for batch in range(8):
        roll=rollout(m,bank,obs,rows,rng)
        episodes+=roll;seq=[s for ep in roll for s in ep['steps']]
        def col(n):return torch.tensor([s[n] for s in seq],device='cuda')
        indexes,actions,pts,old,adv,ret=map(col,['index','action','grid','old','adv','ret'])
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        with torch.no_grad():
            aa,pp,_=table(m,bank,obs,rows)
            err=(joint(aa[indexes],pp[indexes],actions,pts)-old).abs().max().item()
            assert err<.01
        for epoch in range(3):
            perm=list(range(len(seq)));rng.shuffle(perm)
            for ids in [perm[::2],perm[1::2]]:
                unique,inv=torch.unique(indexes[ids],return_inverse=True)
                inputs=[rows[i] for i in unique.tolist()]
                # Reuse repeated states without detaching their gradients.
                chunks=[forward(m,bank,obs,inputs[j:j+12]) for j in range(0,len(inputs),12)]
                ma,mp,val=(torch.cat(z)[inv] for z in zip(*chunks))
                ratio=(joint(ma,mp,actions[ids],pts[ids])-old[ids]).exp()
                obj=torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])
                def kl(a,b):return (a.exp()*(a-b)).sum(-1)
                ix=indexes[ids]
                divergence=(kl(ma,ref_a[ix])+(ma[:,:3].exp()*kl(mp,ref_p[ix])).sum(-1)).mean()
                vf=F.mse_loss(val,ret[ids])
                norm,grad=update(m,opt,-obj.mean()+.5*vf+.06*divergence)
                logs.append(dict(batch=batch,epoch=epoch,old_error=err,loss=-obj.mean().item(),kl=divergence.item(),
                       value_loss=vf.item(),visual_grad=grad,clip=float(((ratio-1).abs()>.2).float().mean())))
        print(seed,batch,len(seq),sum(e['win'] for e in roll),flush=True)
    writej(d/'episodes.json',episodes)
    finish(m,bank,obs,rows,start,logs,d)
def main():
    assert readj(ROOT/'protocol.lock.json')['sha']==sha('v35/plan.json')
    obs=catalog();rows=examples()
    writej(ROOT/'examples.json',rows)
    enc=Encoder();bank={}
    for k,g in rows:
        if k not in bank:
            with Image.open(ROOT/'bank'/f'{k}.png') as im:bank[k]=tensor(enc,im)
    for seed in plan['seeds']:
        torch.manual_seed(seed)
        model=Recovery(enc);d=ROOT/str(seed)
        train_sft(model,bank,obs,rows,d/'warm',seed)
        train_sft(model,bank,obs,rows,d/'sft',seed)
        model.restore(d/'warm/policy.safetensors')
        train_ppo(model,bank,obs,rows,d/'ppo',seed)
if __name__=='__main__':main()

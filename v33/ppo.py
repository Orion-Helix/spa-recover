"""On-policy PPO on a finite Android screenshot MDP, not on logged teacher actions."""
from fit import *
GAMMA=.97
LAM=.95
CLIP=.2
EPISODES=16
def gae(rewards,values):
    adv=0.;out=[]
    for t in reversed(range(len(rewards))):
        nxt=values[t+1] if t+1<len(values) else 0.
        adv=rewards[t]+GAMMA*nxt-values[t]+GAMMA*LAM*adv
        out.append(adv)
    return out[::-1]

@torch.no_grad()
def rollout(m,g,rng,round_id,reference):
    # 12 current and 4 rehearsal trajectories per collection. Model inputs do not contain fault flags.
    episodes=[]
    for i in range(EPISODES):
        row=rng.choice(g['legacy' if i>=12 else 'train'])
        episodes.append(dict(row=row,goal=goals[i%2],fault=bool((i//2)%2),sel=0,swapped=False,
                             done=False,win=False,steps=[]))
    for t in range(plan['budget']):
        active=[ep for ep in episodes if not ep['done']]
        if not active:break
        batch=[(ep['row'],ep['sel'],ep['goal']) for ep in active]
        lp,v,_,_=m(*m.enc.batch(batch))
        a=torch.multinomial(lp.exp(),1).squeeze(-1)
        logp=lp.gather(1,a[:,None]).squeeze(1)
        for ep,item,idx,old,value in zip(active,batch,a.tolist(),logp.tolist(),v.tolist(),strict=True):
            r,s,goal=item
            point=pixel(idx)
            new,submitted,swapped=transition(r,s,goal,point,ep['fault'] and not ep['swapped'])
            blocked=not 56<=point[1]<1178
            ep['swapped']|=swapped
            ep['win']=submitted and new==goal
            ep['done']=submitted or blocked or t+1==plan['budget']
            reward=(1. if ep['win'] else -1.) if ep['done'] else -.04
            ep['steps'].append(dict(item=item,index=idx,old=old,value=value,reward=reward,point=point,
                  injected=swapped,effect=control(r,point) if not swapped else 'option-'+str(850-goal),after=new))
            ep['sel']=new
    records=[];logs=[]
    for ep in episodes:
        seq=ep['steps']
        adv=gae([x['reward'] for x in seq],[x['value'] for x in seq])
        for row,a in zip(seq,adv):
            row.update(advantage=a,ret=a+row['value'])
            records.append(row)
        steps=[]
        for row in seq:
            r,s,goal=row['item']
            steps.append(dict(image=r['images'][str(s)],selected=s,**{k:v for k,v in row.items() if k!='item'}))
        logs.append(dict(collection=round_id,layout=ep['row']['layout'],goal=goal,success=ep['win'],
                        fault=ep['fault'],triggered=ep['swapped'],steps=steps))
    return records,logs

def key(item):
    r,s,g=item
    return (r['images'][str(s)],g)
@torch.no_grad()
def reference_table(m,g):
    all_items=prompts(g['train']+g['legacy'])
    ref={}
    for i in range(0,len(all_items),12):
        batch=all_items[i:i+12]
        probs=m(*m.enc.batch(batch))[0]
        ref.update({key(it):p.detach() for it,p in zip(batch,probs,strict=True)})
    return ref
def ppo(m,g,seed,dest):
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed+3300)
    rng=random.Random(seed+3300)
    opt=optimizer(m,.00005,.000018)
    start=time.perf_counter()
    reference=reference_table(m,g)
    before={n:p.detach().clone() for n,p in m.params().items() if n.startswith('tail.')}
    stats=[];logs=[];updates=[]
    for rnd in range(ROUNDS):
        rows,trajs=rollout(m,g,rng,rnd,reference)
        logs+=trajs
        items=[r['item'] for r in rows]
        ref=torch.stack([reference[key(it)] for it in items])
        def col(k):return torch.tensor([r[k] for r in rows],device='cuda')
        act,old,adv,ret=map(col,('index','old','advantage','ret'))
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        n=len(rows)
        # Check all sampling likelihoods before every batch of updates.
        with torch.no_grad():
            recomputed=torch.cat([m(*m.enc.batch(items[i:i+16]))[0] for i in range(0,n,16)])
            discrepancy=(recomputed.gather(1,act[:,None]).flatten()-old).abs().max().item()
            assert discrepancy<.025,discrepancy
        for epoch in range(PASSES):
            order=list(range(n));rng.shuffle(order)
            for ids in [order[:n//2],order[n//2:]]:
                lp,v,_,_=m(*m.enc.batch([items[i] for i in ids]))
                new=lp.gather(1,act[ids,None]).flatten()
                ratio=(new-old[ids]).exp()
                obj=torch.minimum(ratio*adv[ids],ratio.clamp(1-CLIP,1+CLIP)*adv[ids])
                vf=F.mse_loss(v,ret[ids])
                ent=-(lp.exp()*lp).sum(1).mean()
                kl=(lp.exp()*(lp-ref[ids])).sum(1).mean()
                loss=-obj.mean()+.5*vf+.08*kl-.002*ent
                norm,grad=update(m,opt,loss)
                updates.append(dict(collection=rnd,epoch=epoch,n=len(ids),policy_loss=-obj.mean().item(),
                   value_loss=vf.item(),kl=kl.item(),entropy=ent.item(),clip_fraction=((ratio-1).abs()>CLIP).float().mean().item(),
                   ratio=ratio.mean().item(),grad=norm,vit_grad=grad))
        info=dict(collection=rnd,samples=n,episodes=len(trajs),wins=sum(ep['success'] for ep in trajs),
                  swaps=sum(ep['triggered'] for ep in trajs),max_logp_error=discrepancy,
                  avg_reward=sum(sum(s['reward'] for s in ep['steps']) for ep in trajs)/len(trajs),
                  kl=updates[-1]['kl'],vit_grad=updates[-1]['vit_grad'])
        print(seed,info,flush=True)
        stats.append(info)
    delta=revision(m,before)
    assert delta>0 and len(updates)==EXTRA and any(r['vit_grad']>0 for r in updates)
    m.dump(dest/'policy.safetensors')
    write(dest/'trajectories.json',logs)
    write(dest/'train.json',dict(seed=seed,steps=EXTRA,seconds=time.perf_counter()-start,delta=delta,
         peak_gib=torch.cuda.max_memory_allocated()/2**30,collections=stats,updates=updates,
         gamma=GAMMA,lam=LAM,clip=CLIP,kl_weight=.08,entropy_weight=.002))
def main():
    enc,g=prepare()
    for seed in plan['seeds']:
        dest=ROOT/str(seed)
        m=create(enc,seed);m.restore(dest/'warm/policy.safetensors')
        ppo(m,g,seed,dest/'ppo')
if __name__=='__main__':main()

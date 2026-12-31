"""Controlled SFT and visual PPO on short plans from captured Android states."""
from agent import *
from fit import optimizer,update,revision
from ppo import gae
from scenes import digest
import random,math
def demos():
    folder=outdir/'probe'
    def entry(name,s,**cond):
        ns=read(folder/(name+'.json'))
        n=next(n for n in ns if all(n[k]==v for k,v in cond.items()))
        return dict(image=str(folder/(name+'.png')),skill=s,box=n['box'])
    rows=[entry('home','timer',desc='Timer'),entry('home','watch',desc='Stopwatch'),
          entry('stopwatch','start',desc='Start'),entry('list','create',id='floating_action_button'),
          entry('named0','phone',cls='EditText',text='Phone'),entry('ready0','save',id='editor_menu_save_button')]
    for j in range(7):
        for s in '0123456789':
            r=entry('keys'+str(min(1,j)),s,id='timer_setup_digit_'+s)
            r['image']=str(folder/f'keys{j}.png')
            rows.append(r)
    return rows
def bank(enc,rows):
    out={}
    for r in rows:
        p=r['image']
        if p not in out:
            with Image.open(p) as im:out[p]=tensor(enc,im)
    return out
def batch(buf,rows):
    return (torch.stack([buf[r['image']] for r in rows]),torch.tensor([skills.index(r['skill']) for r in rows],device='cuda'))
def hit(p,r):
    a,b,c,d=r['box']
    return a<=p[0]<c and b<=p[1]<d
def logits(m,buf,items):
    return torch.cat([m(*batch(buf,items[j:j+12]))[0] for j in range(0,len(items),12)])
@torch.no_grad()
def check(m,buf,rows):
    lp=logits(m,buf,rows)
    return sum(hit(xy(i),r) for r,i in zip(rows,lp.argmax(1).tolist()))
def sft(m,buf,rows,d,seed,warm):
    opt=optimizer(m,.0015 if warm else .00022,.00023 if warm else .00004)
    rng=random.Random(seed+int(warm)*100)
    before={k:p.detach().clone() for k,p in m.params().items() if k.startswith('tail.')}
    grid=torch.tensor([xy(i) for i in range(N)],device='cuda')
    steps=plan34['warm' if warm else 'updates']
    logs=[]
    for k in range(steps):
        # Each frame supervises every visible target on it.
        names=list(dict.fromkeys(r['image'] for r in rows))
        chosen=rng.sample(names[:5],4)+rng.sample(names[5:],3)
        h=torch.stack([buf[n] for n in chosen])
        maps=m(h,torch.zeros(len(h),device='cuda',dtype=torch.long))[2]
        chosen_rows=[r for r in rows if r['image'] in chosen]
        idx=[chosen.index(r['image']) for r in chosen_rows]
        sm=maps[idx,[skills.index(r['skill']) for r in chosen_rows]]
        boxes=torch.tensor([r['box'] for r in chosen_rows],device='cuda')
        ctr=(boxes[:,:2]+boxes[:,2:])/2
        scale=((boxes[:,2:]-boxes[:,:2])*.19).clamp(min=24,max=58)
        target=(-.5*((grid[None]-ctr[:,None])/scale[:,None]).square().sum(-1)).softmax(-1)
        losses=-(target*sm).sum(-1)
        weights=torch.tensor([1. if r['skill'].isdigit() else 4. for r in chosen_rows],device='cuda')
        loss=(losses*weights).sum()/weights.sum()
        norm,grad=update(m,opt,loss)
        logs.append(dict(step=k+1,loss=loss.item(),vision_grad=grad))
        if k%32==31 or k==steps-1:print(seed,d.name,k+1,loss.item(),check(m,buf,rows),flush=True)
    m.dump(d/'policy.safetensors')
    write(d/'train.json',dict(delta=revision(m,before),steps=steps,log=logs,fit=check(m,buf,rows)))
def tasks(rows,rng):
    # Semantics of a step are fixed by the same planner as in live testing.
    # End on a miss. Keypad states come from training prefixes, not the test device.
    result=[]
    for i in range(16):
        timer=[rows[0]]+[rows[6+t*10+rng.randrange(10)] for t in range(rng.randint(3,6))]
        result.append([rows[1:3],rows[3:6],timer,rows[3:6]+timer][i%4])
    return result
@torch.no_grad()
def collect(m,buf,rows,rng):
    plans=tasks(rows,rng)
    lp=logits(m,buf,rows)
    values=torch.cat([m(*batch(buf,rows[i:i+12]))[1] for i in range(0,len(rows),12)]).tolist()
    draws=torch.multinomial(lp.exp(),len(plans)*12,replacement=True).tolist()
    records=[]
    for ei,seq in enumerate(plans):
        track=[]
        for t,r in enumerate(seq):
            j=rows.index(r);idx=draws[j][ei*12+t]
            success=hit(xy(idx),r)
            reward=(-1. if not success else 1. if t==len(seq)-1 else .03)
            track.append(dict(j=j,action=idx,old=lp[j,idx].item(),value=values[j],reward=reward))
            if not success:break
        adv=gae([o['reward'] for o in track],[o['value'] for o in track])
        for o,a in zip(track,adv):o.update(adv=a,ret=a+o['value'])
        records.append(dict(plan=[rows.index(r) for r in seq],steps=track,win=success))
    return records
def train_ppo(m,buf,rows,d,seed):
    rng=random.Random(seed+34);torch.manual_seed(seed+34)
    opt=optimizer(m,.00012,.00003)
    before={k:p.detach().clone() for k,p in m.params().items() if k.startswith('tail.')}
    with torch.no_grad():ref=logits(m,buf,rows)
    logs=[];trajs=[]
    for k in range(plan34['updates']//6):
        trails=collect(m,buf,rows,rng)
        trajs+=trails
        items=[o for ep in trails for o in ep['steps']]
        def col(key):return torch.tensor([o[key] for o in items],device='cuda')
        a,old,adv,ret,jj=map(col,['action','old','adv','ret','j'])
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
        with torch.no_grad():
            err=(logits(m,buf,rows)[jj,a]-old).abs().max().item()
            assert err<.01
        for epoch in range(3):
            order=list(range(len(items)));rng.shuffle(order)
            for ids in [order[::2],order[1::2]]:
                # Only unique screenshot-skill pairs need a forward pass.
                which=[items[i]['j'] for i in ids];unique=sorted(set(which))
                lp0,v0,_=m(*batch(buf,[rows[j] for j in unique]))
                take=[unique.index(x) for x in which]
                lp=lp0[take];v=v0[take]
                ratio=(lp.gather(1,a[ids,None]).flatten()-old[ids]).exp()
                obj=torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])
                vf=F.mse_loss(v,ret[ids])
                kl=(lp.exp()*(lp-ref[which])).sum(1).mean()
                ent=-(lp.exp()*lp).sum(1).mean()
                norm,grad=update(m,opt,-obj.mean()+.5*vf+.04*kl-.001*ent)
                logs.append(dict(batch=k,epoch=epoch,vision_grad=grad,old_error=err,loss=-obj.mean().item(),
                    kl=kl.item(),vf=vf.item(),clipped=((ratio-1).abs()>.2).float().mean().item()))
        print(seed,k,len(items),sum(t['win'] for t in trails),flush=True)
    m.dump(d/'policy.safetensors')
    write(d/'episodes.json',trajs)
    write(d/'train.json',dict(delta=revision(m,before),steps=len(logs),log=logs,fit=check(m,buf,rows)))
def main():
    rows=demos()
    write(outdir/'protocol.lock.json',dict(plan=plan34,sha256=digest('v34/plan.json')))
    write(outdir/'samples.json',rows)
    enc=Encoder();buf=bank(enc,rows)
    for seed in plan34['seeds']:
        torch.manual_seed(seed)
        m=Mobile(enc)
        d=outdir/str(seed)
        sft(m,buf,rows,d/'warm',seed,True)
        sft(m,buf,rows,d/'sft',seed,False)
        m.restore(d/'warm/policy.safetensors')
        train_ppo(m,buf,rows,d/'ppo',seed)
if __name__=='__main__':main()

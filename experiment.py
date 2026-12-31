"""Small on-policy option selection experiment, independent of the original trainer."""
import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch import nn
from torch.distributions import Categorical
from prepare import lines, save

BUDGET, ROUNDS, BATCH, EPOCHS = 4, 60, 128, 4
SEEDS = (7, 17, 27)
SUBMIT = 32


def tokens(text):
    return re.findall(r'[a-z]+|\d+(?:\.\d+)?', text.casefold())


def features(goal, options):
    """Only text visible to a user. The demonstration label never enters this function."""
    g = tokens(goal.split(', and price')[0])
    vocab = set(g)
    rows = [tokens(o) for o in options]
    df = Counter(t for row in rows for t in set(row))
    def weight(t):
        return 1 + math.log((1+len(options))/(1+df[t]))
    def score(row):
        words = set(row)
        hits = words & vocab
        digits = {s for s in words if s[0].isdigit()}
        return [len(hits)/max(len(words),1),
                sum(map(weight,hits))/max(sum(map(weight,words)),1),
                float(bool(row) and ' '+' '.join(row)+' ' in ' '+' '.join(g)+' '),
                min(len(hits),5)/5, min(len(words-vocab),5)/5,
                float(bool(digits & vocab)), float(bool(digits-vocab))]
    return torch.tensor([score(r) for r in rows])


def pack(rows):
    x = torch.zeros(len(rows), SUBMIT, 7)
    for i,r in enumerate(rows):
        x[i,:len(r['options'])] = features(r['goal'], r['options'])
    return (x, torch.tensor([len(r['options']) for r in rows]),
            torch.tensor([r['label'] for r in rows]))


class Policy(nn.Module):
    """Shared candidate scorer. Index SUBMIT doubles as the empty selection in observations."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(7,32), nn.Tanh(), nn.Linear(32,16), nn.Tanh())
        self.click = nn.Sequential(nn.Linear(49,32), nn.Tanh(), nn.Linear(32,1))
        self.head = nn.Sequential(nn.Linear(33,32), nn.Tanh(), nn.Linear(32,2))

    def forward(self, x, n, selected):
        visible = torch.arange(SUBMIT)[None,:] < n[:,None]
        chosen = torch.arange(SUBMIT)[None,:] == selected[:,None]
        h = self.trunk(x)
        pooled = h.masked_fill(~visible[:,:,None], -1e6).amax(1)
        active = (h * chosen[:,:,None]).sum(1)
        state = torch.cat((pooled, active, (selected!=SUBMIT).float()[:,None]), 1)
        joint = torch.cat((h, state[:,None,:].expand(-1,SUBMIT,-1)), 2)
        logits = self.click(joint).squeeze(2).masked_fill(~visible, -1e6)
        submit, value = self.head(state).unbind(1)
        return torch.cat((logits,submit[:,None]),1), value


def clone(train, recovery=False):
    x,n,y = train
    model = Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    # Scripted demonstrations. A wrong selection is shown only in the extra BC control.
    states = [torch.full_like(y,SUBMIT), y]
    targets = [y,torch.full_like(y,SUBMIT)]
    if recovery:
        states.append(neighbor(y,n))
        targets.append(y)
    k = len(states)
    for _ in range(55):
        logits,_ = model(x.repeat(k,1,1), n.repeat(k), torch.cat(states))
        loss = nn.functional.cross_entropy(logits,torch.cat(targets))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def neighbor(y,n):
    return torch.where(y+1 < n, y+1, y-1)


def step(y,n,sel,action,armed,last):
    """Fault is applied to the first correct request only. Submission ends the episode."""
    fire = armed & (action == y)
    effect = torch.where(fire,neighbor(y,n),action)
    end = (action==SUBMIT) | last
    updated = torch.where(action==SUBMIT,sel,effect)
    success = (action==SUBMIT) & (sel==y)
    return updated, fire, end, success.float(), effect


def shaped(score, old, new, done, y, beta):
    # gamma = 1. Start empty and set potential to 0 on all terminal states.
    return score + beta * (((new==y) & ~done).float() - (old==y).float())


def gae(rewards, values, done, lam=.95):
    tail = 0
    adv = torch.zeros_like(values)
    for t in reversed(range(len(rewards))):
        vnext = values[t+1] if t+1<len(values) else 0
        tail = rewards[t] - values[t] + (~done[t]).float() * (vnext + lam*tail)
        adv[t] = tail
    return adv, adv+values


@torch.no_grad()
def rollout(model, train, idx, armed, beta):
    x,n,y = (a[idx] for a in train)
    sel = torch.full_like(y,SUBMIT)
    live = torch.ones_like(y,dtype=torch.bool)
    buf = []
    for t in range(BUDGET):
        logits,v = model(x,n,sel)
        dist = Categorical(logits=logits)
        request = dist.sample()
        new,fire,end,score,effect = step(y,n,sel,request,armed,t==BUDGET-1)
        reward = shaped(score,sel,new,end,y,beta)
        buf.append((sel,request,dist.log_prob(request),v,end,reward,live,score,effect))
        sel, armed, live = new, armed & ~fire, live & ~end
    sel,req,lp,v,end,r,mask,score,eff = map(torch.stack,zip(*buf))
    if not torch.allclose((r*mask).sum(0),(score*mask).sum(0)):
        raise RuntimeError('reward conservation')
    adv,ret = gae(r,v,end)
    return [a[mask] for a in (idx.expand_as(sel),sel,req,lp,adv,ret,score,eff,r,v)]


def optimize(base, train, seed, beta, dest):
    model = copy.deepcopy(base)
    opt = torch.optim.Adam(model.parameters(),lr=.0015)
    rng = torch.Generator().manual_seed(seed+100)
    torch.manual_seed(seed+200)
    log, samples = [], []
    for version in range(ROUNDS):
        idx = torch.randint(len(train[1]),(BATCH,),generator=rng)
        armed = torch.rand(BATCH,generator=rng) < .5
        ids,sel,req,old,adv,ret,score,eff,r,v = rollout(model,train,idx,armed,beta)
        if version in (0,1,ROUNDS-1):
            samples.append(dict(version=version,train_index=ids.tolist(),selection=sel.tolist(),
                                requested=req.tolist(),executed=eff.tolist(),old_logp=old.tolist(),
                                old_value=v.tolist(),reward=r.tolist(),score=score.tolist()))
        x,n = train[0][ids],train[1][ids]
        adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        for epoch in range(EPOCHS):
            logits,value = model(x,n,sel)
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(req)-old).exp()
            if epoch==0:
                err = (ratio.detach()-1).abs().max().item()
                if err > 1e-4:
                    raise RuntimeError('stale batch or wrong action')
            actor = -torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
            critic = (ret-value).square().mean()
            loss = actor + .5*critic - .01*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        log.append(dict(version=version,episodes=BATCH,steps=len(ids),wins=int(score.sum()),
                        ratio_error=err,clip_fraction=float(((ratio.detach()-1).abs()>.2).float().mean()),
                        grad_norm=grad.item(),critic=critic.item()))
    lines(dest/'training.jsonl',log)
    lines(dest/'sample_batches.jsonl',samples)
    return model


@torch.no_grad()
def evaluate(model, rows, packed, hide=False):
    x,n,y = packed
    stats = {}
    paths = [dict(uid=t['uid']) for t in rows]
    for mode in ('normal','correct','wrong','inject'):
        sel = dict(correct=y,wrong=neighbor(y,n)).get(mode,torch.full_like(y,SUBMIT))
        live = torch.ones_like(y,dtype=torch.bool)
        armed = torch.full_like(live,mode=='inject')
        fired = torch.full_like(y,-1)
        fixed = torch.zeros_like(live)
        wins = torch.zeros_like(live)
        for path in paths:
            path[mode] = dict(steps=[])
        for t in range(BUDGET):
            obs = torch.full_like(sel,SUBMIT) if hide else sel
            action = model(x,n,obs)[0].argmax(1)
            new,fire,end,score,eff = step(y,n,sel,action,armed,t==BUDGET-1)
            fixed |= live & (fired>=0) & (t-fired<=3) & (new==y) & (action!=SUBMIT)
            fired[live & fire] = t
            wins |= live & score.bool()
            for i in torch.where(live)[0].tolist():
                paths[i][mode]['steps'].append([int(sel[i]),int(action[i]),int(eff[i]),int(new[i])])
            sel, armed, live = new, armed & ~fire, live & ~end
        for i,path in enumerate(paths):
            path[mode]['ok'] = bool(wins[i])
            if mode=='inject':
                path['trigger'] = bool(fired[i]>=0)
                path['recovered'] = bool(fixed[i] & wins[i]) if path['trigger'] else None
        stats[mode] = int(wins.sum())
    stats.update(N=len(rows),paired=sum(p['correct']['ok'] and p['wrong']['ok'] for p in paths),
                 triggered=sum(p['trigger'] for p in paths),
                 recovered=sum(p['recovered'] is True for p in paths),
                 normal_steps=sum(len(p['normal']['steps']) for p in paths))
    return stats, paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/tasks.json'))
    parser.add_argument('--out',type=Path,default=Path('runs'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tasks = json.loads(args.data.read_text(encoding='utf8'))
    groups = {k:[r for r in tasks if r['split']==k] for k in ('train','valid','test')}
    packed = {k:pack(v) for k,v in groups.items()}
    save(args.out/'config.json',dict(python=sys.version,torch=torch.__version__,device='cpu',
         seeds=SEEDS,budget=BUDGET,batch=BATCH,rounds=ROUNDS,epochs=EPOCHS,train_fault=.5,
         gamma=1,gae_lambda=.95,clip=.2,entropy=.01,lr=.0015,bc_steps=55,bc_lr=.008))
    summary = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        base = clone(packed['train'])
        torch.manual_seed(seed)
        extra = clone(packed['train'],True)
        summary[seed] = {}
        for name,beta in [('bc',None),('bc_recovery',None),('terminal',0.),('progress',.5)]:
            dest = args.out/str(seed)/name
            dest.mkdir(parents=True,exist_ok=True)
            model = (base if name=='bc' else extra) if beta is None else optimize(
                base,packed['train'],seed,beta,dest)
            torch.save(model.state_dict(),dest/'policy.pt')
            result = {}
            for split in ('valid','test'):
                result[split],paths = evaluate(model,groups[split],packed[split])
                lines(dest/(split+'.jsonl'),paths)
            summary[seed][name] = result
            print(seed,name,result['test'],flush=True)
    save(args.out/'metrics.json',summary)


if __name__=='__main__':
    main()

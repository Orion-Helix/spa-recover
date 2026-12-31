"""Shared visual SFT warm start. Model selection is independent of test scores."""
import random,time
from policy import *
BATCH=12
WARM=160
ROUNDS=8
PASSES=3
# 2 minibatches x 3 PPO passes x 8 fresh collections.
EXTRA=2*PASSES*ROUNDS

def optimizer(m,lr,vit):
    ps=m.params()
    return torch.optim.AdamW([{'params':[v for n,v in ps.items() if n.startswith('tail.')],'lr':vit},
       {'params':[v for n,v in ps.items() if not n.startswith(('tail.','critic.'))],'lr':lr},
       {'params':m.critic.parameters(),'lr':.001}],weight_decay=.001)

def update(m,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(list(m.params().values()),2.,error_if_nonfinite=True)
    visual=torch.stack([p.grad.square().sum() for n,p in m.params().items() if n.startswith('tail.')]).sum().sqrt()
    opt.step()
    return float(norm),float(visual)

def supervised(m,items):
    lp,value,maps,gate=m(*m.enc.batch(items))
    coords=torch.tensor([[[.5*(r['boxes'][k][0]+r['boxes'][k][2]),.5*(r['boxes'][k][1]+r['boxes'][k][3])]
               for k in ('option-350','option-500','add')] for r,_,_ in items],device='cuda')
    grid=torch.arange(N,device='cuda')
    dx=((grid%W+.5)-coords[:,:,0,None]*W/720)/1.4
    dy=((grid//W+.5)-coords[:,:,1,None]*H/1280)/.59
    heat=F.softmax(-.5*(dx.square()+dy.square()),dim=-1)
    add=torch.tensor([float(s==g) for r,s,g in items],device='cuda')
    cls=torch.tensor([2 if s==g else int(g==500) for r,s,g in items],device='cuda')
    labels=heat[torch.arange(len(items)),cls]
    # Supervision for the marginal click distribution, the three spatial maps and selection gate.
    spatial=-(heat*maps).sum(-1).mean()
    action=-(labels*lp).sum(-1).mean()
    return action+.7*spatial+1.2*F.binary_cross_entropy_with_logits(gate,add)
def revision(m,ref):
    return math.sqrt(sum((p.detach()-ref[n]).square().sum().item() for n,p in m.params().items() if n.startswith('tail.')))
def supervised_fit(m,g,seed,steps,folder,warm):
    folder.mkdir(exist_ok=True,parents=True)
    rng=random.Random(seed+int(not warm)*1000)
    opt=optimizer(m,.0012 if warm else .00018,.00022 if warm else .00004)
    before={n:p.detach().clone() for n,p in m.params().items() if n.startswith('tail.')}
    history=[]
    start=time.perf_counter()
    bank=prompts(g['train'])
    past=prompts(g['legacy'])
    for t in range(1,steps+1):
        items=rng.sample(bank,9)+rng.sample(past,3)
        rng.shuffle(items)
        loss=supervised(m,items)
        norm,grad=update(m,opt,loss)
        rec=dict(step=t,loss=loss.item(),grad=norm,vit_grad=grad)
        if t==1 or t%40==0 or t==steps:
            for name in ('dev','legacy'):
                rec[name]=m.evaluate(g[name])['metrics']['hits']
            print(seed,folder.name,rec,flush=True)
        history.append(rec)
    delta=revision(m,before)
    assert delta>0 and max(r['vit_grad'] for r in history)>0
    m.dump(folder/'policy.safetensors')
    write(folder/'train.json',dict(seed=seed,steps=steps,seconds=time.perf_counter()-start,delta=delta,
         peak_gib=torch.cuda.max_memory_allocated()/2**30,trainable=sum(p.numel() for p in m.params().values()),
         visual_trainable=sum(p.numel() for n,p in m.params().items() if n.startswith('tail.')),log=history))
def create(enc,seed):
    torch.manual_seed(seed)
    enc.reset()
    return Actor(enc)
def prepare():
    g=groups()
    enc=Encoder()
    enc.preload(g['train']+g['dev']+g['legacy'])
    print('cached',len(enc.cache),'frames',flush=True)
    return enc,g
def main():
    enc,g=prepare()
    for seed in plan['seeds']:
        m=create(enc,seed)
        dest=ROOT/str(seed)
        supervised_fit(m,g,seed,WARM,dest/'warm',True)
        supervised_fit(m,g,seed,EXTRA,dest/'sft',False)
if __name__=='__main__':main()

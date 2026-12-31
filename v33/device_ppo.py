"""Independent on-device PPO smoke run. No test profile or evaluated checkpoint is updated."""
from ppo import *
from collect import install,smoke,begin,frame,inject_pixels,center
from play import judge
def main():
    install()
    seed=33
    root=ROOT/'device_update'
    enc=Encoder()
    m=create(enc,seed)
    m.restore(ROOT/str(seed)/'warm/policy.safetensors')
    before={n:p.detach().clone() for n,p in m.params().items() if n.startswith('tail.')}
    rows=[];hidden=[];logs=[]
    torch.manual_seed(2026)
    for i in [60,65]:
        assert i in plan['train'] and i not in plan['new_test']
        begin(i)
        boxes={k:v['box'] for k,v in smoke.controls().items()}
        for goal in goals:
            for fault in [False,True]:
                if goal!=350 or fault:begin(i)
                swapped=False;seq=[]
                for t in range(plan['budget']):
                    path=root/f'{i}-{goal}-{int(fault)}'/f'{t}.png'
                    im=frame(path)
                    with torch.no_grad():
                        h=enc.encode(im);hidden.append(h)
                        lp,v,_,_=m(h[None],torch.tensor([int(goal==500)],device='cuda'))
                        a=int(torch.multinomial(lp[0].exp(),1))
                    pt=pixel(a)
                    fired=fault and not swapped and inside(pt,boxes[f'option-{goal}'])
                    xy=center(boxes[f'option-{850-goal}']) if fired else pt
                    swapped|=fired
                    valid=56<=xy[1]<1178
                    if valid:inject_pixels(xy)
                    state=smoke.snapshot()
                    done=state['qty']>0 or not valid or t+1==plan['budget']
                    win=judge(state,i,goal)
                    reward=(1. if win else -1.) if done else -.04
                    seq.append(dict(image=path.as_posix(),layout=i,goal=goal,index=a,requested=pt,
                       executed=xy if valid else None,injected=fired,after=state,old=lp[0,a].item(),value=v.item(),reward=reward))
                    if done:break
                frame(path.with_name('end.png'))
                adv=gae([s['reward'] for s in seq],[s['value'] for s in seq])
                for s,u in zip(seq,adv):s.update(advantage=u,ret=u+s['value'])
                rows+=seq
                logs.append(dict(layout=i,goal=goal,fault=fault,steps=seq,success=win))
                print(i,goal,fault,win,flush=True)
                write(root/'episodes.json',logs)
    x=torch.stack(hidden)
    def col(k):return torch.tensor([s[k] for s in rows],device='cuda')
    g=(col('goal')==500).long()
    act,old,adv,ret=map(col,('index','old','advantage','ret'))
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    with torch.no_grad():
        ref=m(x,g)[0]
        err=(ref.gather(1,act[:,None]).flatten()-old).abs().max().item()
        assert err<.025,err
    opt=optimizer(m,.00005,.000018)
    updates=[]
    for epoch in range(PASSES):
        for ids in torch.randperm(len(rows),device='cuda').chunk(2):
            lp,v,_,_=m(x[ids],g[ids])
            ratio=(lp.gather(1,act[ids,None]).flatten()-old[ids]).exp()
            obj=torch.minimum(ratio*adv[ids],ratio.clamp(1-CLIP,1+CLIP)*adv[ids])
            kl=(lp.exp()*(lp-ref[ids])).sum(1).mean()
            entropy=-(lp.exp()*lp).sum(1).mean()
            vf=F.mse_loss(v,ret[ids])
            norm,grad=update(m,opt,-obj.mean()+.5*vf+.08*kl-.002*entropy)
            updates.append(dict(epoch=epoch,vit_grad=grad,policy_loss=-obj.mean().item(),value_loss=vf.item(),kl=kl.item()))
    delta=revision(m,before)
    assert delta>0 and any(u['vit_grad']>0 for u in updates)
    m.dump(root/'policy.safetensors')
    write(root/'train.json',dict(samples=len(rows),episodes=len(logs),delta=delta,max_logp_error=err,updates=updates))
    print('device PPO',len(rows),delta,err)
if __name__=='__main__':main()

"""Secondary, post-hoc diagnostic: freeze SFT's live numeric-key screenshots; compare all six checkpoints."""
from train import *
from audit import point
@torch.no_grad()
def main():
    samples=[]
    for name in ['timerA','timerB','timerC','smallTimer']:
        f=outdir/'live/sft'/name
        episode=read(f/'episode.json')
        ns=read(f/'timer.json')
        for e in episode['events']:
            if not e.get('skill','').isdigit():continue
            s=e['skill']
            boxes=[n['box'] for n in ns if n['id']=='timer_setup_digit_'+s]
            if len(boxes)!=1:raise ValueError('keypad unavailable')
            samples.append(dict(image=e['image'],skill=s,box=boxes[0],dpi=episode['dpi'],case=name))
    enc=Encoder()
    buf=bank(enc,samples)
    model=Mobile(enc)
    grid=torch.tensor([point(i) for i in range(N)],device='cuda')
    result=[]
    for seed in plan34['seeds']:
        for branch in ['sft','ppo']:
            model.restore(outdir/str(seed)/branch/'policy.safetensors')
            lp=logits(model,buf,samples)
            preds=[]
            for p,r in zip(lp,samples):
                x,y=point(p.argmax().item())
                l,t,b,d=r['box']
                x1,y1=grid.T
                mask=(l<=x1)&(x1<b)&(t<=y1)&(y1<d)
                preds.append(dict(**r,x=x,y=y,hit=hit([x,y],r),mass=float(p.exp()[mask].sum()),
                     margin=min(x-l,y-t,b-x,d-y)))
            info=dict(seed=seed,method=branch,hits=sum(r['hit'] for r in preds),
                      mass=sum(r['mass'] for r in preds)/len(preds),min_margin=min(r['margin'] for r in preds))
            print(info,flush=True)
            result.append(dict(**info,predictions=preds))
    write(outdir/'keypad.json',result)
if __name__=='__main__':main()

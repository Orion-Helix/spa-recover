"""Single-frame supervised LoRA. Split by product theme before fitting."""
import math,random,time
from vision import *
import peft

def action_loss(model,frames,examples):
    b,labels=frames.batch(examples)
    # Select only hidden positions that predict a supervised response token.
    # Teacher forcing shifts once, excludes the entire prompt and padding.
    active=(labels[:,1:]!=-100)
    logits_at=torch.where(active.any(0))[0]
    labels=labels[:,1:][:,logits_at]
    out=model(**b,use_cache=False,logits_to_keep=logits_at)
    return torch.nn.functional.cross_entropy(out.logits.float().flatten(0,1),labels.flatten()),int(active.sum())

@torch.inference_mode()
def valid_loss(m,f,valid):
    m.eval()
    values=[action_loss(m,f,valid[i:i+4]) for i in range(0,len(valid),4)]
    return sum(l.item()*n for l,n in values)/sum(n for l,n in values)

@torch.inference_mode()
def decode_check(m,f,rows,examples):
    m.eval()
    records=[]
    for i in range(0,len(rows),6):
        group=examples[i:i+6]
        b,_=f.batch(group)
        assert b['attention_mask'].all()
        y=m.generate(**b,max_new_tokens=68,do_sample=False,use_cache=True,pad_token_id=f.tok.pad_token_id,
                     eos_token_id=f.tok.eos_token_id,top_p=1.,temperature=1.,top_k=50)
        for r,tokens in zip(rows[i:i+6],y[:,b['input_ids'].shape[1]:],strict=True):
            raw=f.tok.decode(tokens,skip_special_tokens=True).strip()
            point=parse(raw)
            x0,y0,x1,y1=r['box']
            hit=point is not None and x0<=point[0]<x1 and y0<=point[1]<y1
            records.append(dict(image=r['image'],goal=r['goal'],expected=answer(r),raw=raw,
                                pixels=point,hit=hit))
    return records

def main():
    global OUT
    middle='--middle' in sys.argv
    original=OUT
    torch.manual_seed(32)
    rng=random.Random(32)
    frames=Frames()
    rows=json.loads((OUT/'demos/samples.json').read_bytes())
    if middle:
        rows+=json.loads((OUT/'middle/samples.json').read_bytes())
        OUT=original/'extended'
        OUT.mkdir(exist_ok=True)
    train=[r for r in rows if r['split']=='train']
    valid=[r for r in rows if r['split']=='valid']
    assert (len(train),len(valid))==((144,36) if middle else (96,24))
    assert not {r['layout']//4%10 for r in train}&{r['layout']//4%10 for r in valid}
    def encode(r):return frames.encode(Image.open(r['image']),r['goal'],answer(r))
    a=list(map(encode,train))
    v=list(map(encode,valid))
    prompts=[frames.encode(Image.open(r['image']),r['goal']) for r in valid]
    for test,full in zip(prompts,v):
        assert torch.equal(full['input_ids'][full['labels']==-100],test['input_ids'])
    if middle:
        m=PeftModel.from_pretrained(load('base'),original/'adapter',is_trainable=True)
    else:
        m=load('train')
    params={n:p for n,p in m.named_parameters() if p.requires_grad}
    assert all('lora_' in n for n in params)
    print('trainable',sum(p.numel() for p in params.values()),'vision',sum(p.numel() for n,p in params.items() if 'visual' in n),flush=True)
    report=dict(base='Qwen/Qwen2.5-VL-3B-Instruct',revision=Path('v32/revision.txt').read_text().strip(),
         device=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
         peft=peft.__version__,train=len(a),validation=len(v),seed=32,lr=1e-4,batch=4,
         pixels=SIZE,trainable=sum(p.numel() for p in params.values()),
         image_tokens=int(a[0]['image_grid_thw'].prod())//4,
         visual_trainable=sum(p.numel() for n,p in params.items() if 'visual' in n),epochs=[])
    if middle:report.update(lr=5e-5,initialized_from='runs/v32/adapter')
    before=valid_loss(m,frames,v)
    raw=decode_check(m,frames,valid,prompts)
    save(OUT/'valid_base.json',raw)
    report.update(nll_before=before,hits_before=sum(r['hit'] for r in raw))
    print('base',report,flush=True)
    opt=torch.optim.AdamW(list(params.values()),lr=report['lr'],weight_decay=.01)
    best=(-1,-1e10)
    step=0
    with (OUT/'train.jsonl').open('w') as log:
        for epoch in range(1,9):
            m.train()
            rng.shuffle(a)
            t=time.perf_counter()
            total=0.
            for j in range(0,len(a),4):
                step+=1
                opt.param_groups[0]['lr']=report['lr']*min(1,step/6)*(.5 if epoch>=6 else 1.)
                opt.zero_grad(set_to_none=True)
                loss,n=action_loss(m,frames,a[j:j+4])
                loss.backward()
                if step==1:
                    for kind in ('visual','language_model'):
                        gradients=[p.grad.float().square().sum() for name,p in params.items() if kind in name and p.grad is not None]
                        norm=torch.stack(gradients).sum().sqrt().item()
                        assert math.isfinite(norm) and norm>0
                        report[kind+'_first_grad']=norm
                grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                opt.step()
                stats=dict(step=step,epoch=epoch,loss=loss.item(),grad=grad.item(),supervised=n)
                total+=loss.item()
                print(json.dumps(stats),file=log,flush=True)
                if step==1 or step%12==0:print(stats,flush=True)
            seconds=time.perf_counter()-t
            nll=valid_loss(m,frames,v)
            raw=decode_check(m,frames,valid,prompts)
            hits=sum(r['hit'] for r in raw)
            save(OUT/f'valid_{epoch}.json',raw)
            summary=dict(epoch=epoch,steps=step,train_loss=total/(len(a)/4),train_seconds=seconds,valid_nll=nll,
                         valid_hits=hits,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            report['epochs'].append(summary)
            print(summary,flush=True)
            if (hits,-nll)>best:
                best=(hits,-nll)
                report.update(best_epoch=epoch,best_nll=nll,best_hits=hits)
                m.save_pretrained(OUT/'adapter',safe_serialization=True)
            save(OUT/'train.json',report)
            if hits==len(v) and epoch>=(1 if middle else 3):break
if __name__=='__main__':main()

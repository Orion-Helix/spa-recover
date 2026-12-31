"""Post-hoc paired diagnostic on the exact same post-fault visual observations for all seeds."""
from policy35 import *
import statistics
from collections import defaultdict
@torch.no_grad()
def run():
    rows=readj(ROOT/'live/episodes.json')
    # Freeze SFT's frames once. This is not an additional Android rollout.
    data=[]
    for row in rows:
        if row['method']!='sft' or row['condition']!='fault':continue
        for f in row['faults']:
            if not f['verified']:continue
            ev=row['events'][f['step']+1]
            k=f['position']
            expected={'replace':'erase','double':'erase','overwrite':'erase','switch':'timer','drop':row['goal'][k-1]}[f['kind']]
            data.append(dict(case=row['id'],kind=f['kind'],image=ev['image'],goal=row['policy_target'],expected=expected))
    assert data
    reader=Reader()
    enc=Encoder()
    model=Recovery(enc)
    frames=[Image.open(r['image']).convert('RGB') for r in data]
    inputs=make_batch([tensor(enc,im) for im in frames],[reader.read(im) for im in frames],[r['goal'] for r in data])
    grid=torch.tensor([xy(i) for i in range(1008)],device='cuda')
    result=[]
    for seed in plan['seeds']:
        for method in ['warm','sft','ppo']:
            model.restore(ROOT/str(seed)/method/'policy.safetensors')
            ma,mp,_=model(*inputs)
            records=[]
            for j,r in enumerate(data):
                s=reader.read(frames[j])
                k=r['expected'];a={'erase':1,'timer':2}.get(k,0)
                lo,top,right,bottom=HIT[k]
                xs,ys=grid.T
                mask=(lo<=xs)&(xs<right)&(top<=ys)&(ys<bottom)
                choice=int(ma[j].argmax())
                match=bool(a==choice and option(choice,s,r['goal'])==k and mask[mp[j,choice].argmax()])
                prob=float(ma[j,a].exp()*mp[j,a].exp()[mask].sum()) if option(a,s,r['goal'])==k else 0.
                records.append(dict(**r,hit=match,prob=prob))
            info=dict(seed=seed,method=method,n=len(records),hits=sum(x['hit'] for x in records),
                 joint_probability=statistics.mean(x['prob'] for x in records))
            print(info,flush=True)
            result.append(dict(**info,records=records))
    writej(ROOT/'recheck.json',result)
if __name__=='__main__':run()

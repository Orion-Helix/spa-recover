"""Diagnostic only. Evaluate nine frozen checkpoints on one shared, deduplicated set of real observations."""
from screen36 import *
from policy35 import Encoder,Recovery,torch,tensor,make_batch,option
from statistics import mean
def expected(obs,goal):
    if obs is None:return 'timer'
    if obs==goal:return 'finish'
    if not goal.startswith(obs):return 'erase'
    return goal[len(obs)]
def frames():
    data={}
    for c,cond,m in schedule(locked()):
        r=readj(location(c,cond,m)/'episode.json')
        for i,e in enumerate(r['events']):
            v=e['visible']
            if v in ('MENU','UNKNOWN'):continue
            goal=e['goal'];key=(c['height'],goal,v)
            label=expected(v,goal)
            item=data.setdefault(key,dict(height=c['height'],image=e['image'],goal=goal,visible=v,
                                         label=label,post_error=False))
            if i and r['events'][i-1]['fault'] and r['events'][i-1]['fault']['expect']==v:
                if not item['post_error']:item.update(post_error=True,image=e['image'])
    return list(data.values())
@torch.no_grad()
def main():
    rows=frames()
    enc=Encoder();model=Recovery(enc)
    features=[]
    for r in rows:
        with Image.open(r['image']) as im:
            assert state(im)==r['visible']
            features.append(tensor(enc,im.convert('RGB').resize((1080,2400),Image.Resampling.LANCZOS)))
    masks={}
    for h in {r['height'] for r in rows}:
        masks[h]={k:torch.tensor([inside(point(i,h),b) for i in range(1008)],device='cuda')
                  for k,b in geometry(h).items()}
    results=[]
    for seed in SEEDS:
        for m in ('warm',*METHODS):
            model.restore(checkpoint(seed,m))
            preds=[]
            for start in range(0,len(rows),16):
                batch=rows[start:start+16]
                a,p,_=model(*make_batch(features[start:start+16],[r['visible'] for r in batch],[r['goal'] for r in batch]))
                for j,r in enumerate(batch):
                    k=r['label'];target={'erase':1,'timer':2,'finish':3}.get(k,0)
                    y=int(a[j].argmax())
                    h=r['height'];tap=point(int(p[j,y].argmax()),h) if y!=3 else None
                    name=option(y,r['visible'],r['goal'])
                    match=(k==name and (target==3 or inside(tap,geometry(h)[k])))
                    prob=float(a[j,target].exp())
                    if target!=3:prob*=float(p[j,target].exp()[masks[h][k]].sum())
                    preds.append(dict(choice=name,tap=tap,hit=match,prob=prob))
            result=dict(seed=seed,method=m)
            for name,fn in [('all',lambda r:True),('new',lambda r:r['height']!=2400),
                             ('repair',lambda r:r['post_error'] and r['height']!=2400)]:
                ps=[v for r,v in zip(rows,preds) if fn(r)]
                result[name]=dict(n=len(ps),hits=sum(v['hit'] for v in ps),
                            mean_probability=mean(v['prob'] for v in ps) if ps else None)
            print(result,flush=True)
            results.append(dict(**result,predictions=preds))
    writej(ROOT36/'recheck.json',dict(samples=rows,results=results))
if __name__=='__main__':main()

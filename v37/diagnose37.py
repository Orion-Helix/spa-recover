"""Post-training transfer/retention diagnostics on deduplicated real screenshots. No device steps."""
from fit37 import table
from model37 import *
def path_result(policy,start,g):
    s=start
    steps=[]
    for t in range((start^g).bit_count()+1):
        a=policy[s,g]
        steps.append(a)
        if a==5:return steps,('pass' if s==g else 'wrong')
        s^=1<<a
        if s not in STATES:return steps,'capacity' if s else 'exit'
    return steps,'budget'
@torch.no_grad()
def run():
    lock();enc=Encoder();model=Planner(enc)
    pairs=[(s,c['goal']) for s in STATES for c in CASES]
    results=[]
    for app in APPS:
        bank=bank37(enc,app,STATES)
        for seed in SEEDS:
            for method,version in [('warm','base')]+[(m,v) for m in MODES for v in ('base','few')]:
                p=weights(seed,method,version);model.restore(p)
                lp,_=table(model,bank,pairs)
                policy=dict(zip(pairs,lp.argmax(1).tolist()))
                traces=[]
                for s,g in pairs:
                    if s==g or s in FEW:continue
                    seq,result=path_result(policy,s,g)
                    traces.append(dict(start=s,goal=g,actions=seq,reason=result))
                assert len(traces)==72
                hits=sum(t['reason']=='pass' for t in traces)
                print(app,seed,method,version,hits,flush=True)
                results.append(dict(app=app,seed=seed,method=method,version=version,
                         checkpoint=digest(p),hits=hits,traces=traces))
    write37(ROOT/'diagnostic.json',results)
if __name__=='__main__':run()

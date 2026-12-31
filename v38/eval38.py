"""Replay all 72 no-drop paths per app and seed on frozen policies. No device events here."""
from spec38 import *
from fit37 import Encoder,Planner,bank37,table,torch
from diagnose37 import path_result
@torch.no_grad()
def run():
    key=locked()
    archive=read(ROOT/'fit'/'lock.json')
    assert archive['plan']==key and len(archive['models'])==24
    assert all(digest(p)==v for p,v in archive['models'].items())
    enc=Encoder()
    m=Planner(enc)
    results=[]
    pairs=[(s,c['goal']) for s in STATES for c in CASES]
    old=read(PRIOR/'diagnostic.json')
    for app in APPS:
        b=bank37(enc,app,STATES)
        for seed in SEEDS:
            trials=[('original','base'),('before','few')]+[(method,arm) for arm in ARMS for method in MODES]
            for method,arm in trials:
                p=teacher(seed) if method=='original' else checkpoint(seed,method,arm)
                m.restore(p)
                lp,_=table(m,b,pairs)
                policy=dict(zip(pairs,lp.argmax(1).tolist()))
                traces=[]
                for s,g in pairs:
                    if s==g or s in FEW:continue
                    seq,reason=path_result(policy,s,g)
                    traces.append(dict(start=s,goal=g,actions=seq,reason=reason))
                assert len(traces)==72
                if method in ('original','before'):
                    stored=next(x for x in old if x['app']==app and x['seed']==seed and
                                x['method']=='sft' and x['version']==arm)
                    assert stored['traces']==traces and digest(p)==stored['checkpoint']
                hits=sum(x['reason']=='pass' for x in traces)
                results.append(dict(app=app,seed=seed,method=method,arm=arm,hash=digest(p),hits=hits,traces=traces))
                print(app,seed,method,arm,hits,flush=True)
    save(ROOT/'offline.json',dict(plan=key,results=results))
if __name__=='__main__':run()

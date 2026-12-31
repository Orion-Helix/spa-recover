"""Offline evidence audit. Reads images and saved model tensors without importing PyTorch."""
from spec38 import *
from audit37 import check,Judge,load_file,np,math,Counter
from statistics import mean

def roll_check(ep):
    g=ep['goal'];seq=ep['steps'];s=seq[0]['state']
    assert g in GOALS and s!=g
    assert ep['budget']==(s^g).bit_count()+1+int(ep['drop']>=0)
    assert -1<=ep['drop']<(s^g).bit_count()
    for t,e in enumerate(seq):
        assert s==e['state'] and s in STATES and math.isfinite(e['old']) and e['old']<=0
        a=e['action'];assert 0<=a<=5
        win=a==5 and s==g
        if a!=5 and ep['drop']!=t:s^=1<<a
        end=t==len(seq)-1
        assert end==(a==5 or s not in STATES or t+1==ep['budget'])
        assert e['after']==s and e['reward']==((1 if win else -1) if end else 0)
    assert win==ep['win']
    value=adv=0.
    for e in reversed(seq):
        adv=e['reward']+.97*value-e['value']+.97*.95*adv
        value=e['value']
        assert abs(adv-e['adv'])<1e-5 and abs(value+adv-e['ret'])<1e-5

def training(key):
    archive=read(ROOT/'fit'/'lock.json')
    assert archive['plan']==key and len(archive['models'])==24
    out=[]
    for s in SEEDS:
        init=load_file(str(initial(s)))
        mem=read(ROOT/'fit'/str(s)/'memory.json')
        assert mem['teacher']==digest(teacher(s)) and mem['examples']==buffer37(s)
        assert all(x['goal'] in GOALS and x['state'] in STATES for x in mem['examples'])
        logits=np.array(mem['logp'])
        assert logits.shape==(CAP,6) and np.allclose(np.exp(logits).sum(1),1)
        for arm in ARMS:
            for method in MODES:
                p=checkpoint(s,method,arm)
                v=read(p.parent/'train.json')
                assert [s,arm,method,key]==[v[k] for k in ['seed','arm','method','plan']]
                assert v['initial']==digest(initial(s)) and v['output']==archive['models'][p.as_posix()]==digest(p)
                final=load_file(str(p))
                assert init.keys()==final.keys() and all(np.isfinite(x).all() for x in final.values())
                delta=math.sqrt(sum(float(np.sum((final[n]-init[n])**2)) for n in init if n.startswith('tail.')))
                assert delta>0 and math.isclose(v['vision_delta'],delta,rel_tol=1e-4)
                log=v['updates']
                assert len(log)==N and max(x['visual_grad'] for x in log)>0
                kd=arm in ('replay','both')
                joint=arm in ('joint','both')
                rng=random.Random(s+3900)
                for x in log:
                    assert math.isfinite(x['loss']) and x['kd']>=-1e-5
                    assert x['replay']==(rng.sample(range(CAP),12) if kd else [])
                entry=dict(seed=s,arm=arm,method=method,replays=sum(len(x['replay']) for x in log),
                           updates=N,vision_delta=delta)
                if method=='sft':
                    for x in log:
                        items=x['examples']
                        assert len(items)==32
                        assert all(a in APPS and i in STATES and g in GOALS for a,i,g in items)
                        assert sum(a=='files' for a,i,g in items)==(16 if joint else 0)
                else:
                    eps=read(p.parent/'episodes.json')
                    assert len(eps)==128 and max(x['old_error'] for x in log)<.025
                    for i,ep in enumerate(eps):
                        assert ep['app']==('files' if joint and i%4>=2 else 'contacts')
                        roll_check(ep)
                    for b in range(4):
                        n=sum(len(e['steps']) for e in eps[b*32:b*32+32])
                        for epoch in range(3):
                            mb=[x for x in log if x['batch']==b and x['epoch']==epoch]
                            assert len(mb)==2 and sorted(i for x in mb for i in x['fresh_indices'])==list(range(n))
                    entry.update(episodes=len(eps),decisions=sum(len(e['steps']) for e in eps),
                                 wins=sum(e['win'] for e in eps))
                out.append(entry)
    return out

def trace_set(row):
    ids=set();ok=set()
    for tr in row['traces']:
        s,g=tr['start'],tr['goal']
        assert s in STATES and s not in FEW and s!=g and g in {c['goal'] for c in CASES}
        ident=(row['seed'],s,g);ids.add(ident)
        limit=(s^g).bit_count()+1
        reason='budget'
        for i,a in enumerate(tr['actions']):
            assert reason=='budget' and 0<=a<=5 and i<limit
            if a==5:reason='pass' if s==g else 'wrong'
            else:
                s^=1<<a
                if s not in STATES:reason='exit' if not s else 'capacity'
        assert reason==tr['reason']
        if reason=='budget':assert len(tr['actions'])==limit
        if reason=='pass':ok.add(ident)
    assert len(ids)==len(row['traces'])==72 and len(ok)==row['hits']
    return ok

def offline(key):
    doc=read(ROOT/'offline.json')
    assert key==doc['plan'] and len(doc['results'])==60
    pooled={};scores={}
    for r in doc['results']:
        app,s,m,v=(r[k] for k in ('app','seed','method','arm'))
        path=teacher(s) if m=='original' else checkpoint(s,m,v)
        assert r['hash']==digest(path)
        if m in ('original','before'):
            ref=next(y for y in read(PRIOR/'diagnostic.json') if (y['app'],y['seed'],y['method'],y['version'])==(app,s,'sft',v))
            assert r['traces']==ref['traces']
        k=m if m in ('original','before') else m+'_'+v
        assert (app,k,s) not in pooled
        pooled[app,k,s]=trace_set(r)
    def passes(app,k):
        return set().union(*(pooled[app,k,s] for s in SEEDS))
    old=passes('files','original');before=passes('files','before');new=passes('contacts','before')
    for k in ['original','before']+[m+'_'+arm for m in MODES for arm in ARMS]:
        f=passes('files',k);c=passes('contacts',k)
        scores[k]=dict(files=len(f),contacts=len(c),total=len(f)+len(c),lost=len(old-f),
           recovered=len((old-before)&f),new_losses=len(before-f),contact_losses=len(new-c),contact_gains=len(c-new),
           seeds={s:[len(pooled[a,k,s]) for a in APPS] for s in SEEDS})
    return scores

def prevention(key):
    root=ROOT/'prevention'
    data=read(root/'results.json')
    assert key==data['plan'] and len(data['results'])==48
    previous=read(PRIOR/'diagnostic.json')
    summary={}
    for branch in MODES:
        ref={}
        for seed in SEEDS:
            ref[seed]=next(r for r in previous if (r['method'],r['app'],r['version'],r['seed'])==(branch,'files','base',seed))
        initial_hits=set().union(*(trace_set(x) for x in ref.values()))
        for arm in ARMS:
            passed={a:set() for a in APPS}
            drift={a:0 for a in APPS}
            for seed in SEEDS:
                path=root/str(seed)/branch/arm/'policy.safetensors'
                teacher_logits=np.asarray(read(path.parent.parent/'teacher.json'))
                assert teacher_logits.shape==(128,6) and np.allclose(np.exp(teacher_logits).sum(1),1)
                log=read(path.with_suffix('.json'))
                assert log['start']==digest(weights(seed,branch,'base')) and log['final']==digest(path)
                assert len(log['steps'])==N and log['delta']>0
                original=read(path.parent.parent/'new'/'policy.json')
                for i,step in enumerate(log['steps']):
                    examples=step['examples']
                    assert examples[:24]==original['steps'][i]['examples']
                    assert all(a=='contacts' and x in FEW and g in FEW for a,x,g in examples[:24])
                    assert len(examples)==(48 if arm in ('joint','both') else 24)
                    assert all(a=='files' and x in STATES and g in GOALS for a,x,g in examples[24:])
                    assert len(step['replay'])==(12 if arm in ('replay','both') else 0)
                    assert math.isfinite(step['loss'])
                for app in APPS:
                    matches=[r for r in data['results'] if (r['seed'],r['method'],r['arm'],r['app'])==(seed,branch,arm,app)]
                    assert len(matches)==1
                    row=matches[0]
                    assert row['hash']==log['final']
                    if arm=='new':
                        old=next(r for r in previous if (r['method'],r['app'],r['version'],r['seed'])==(branch,app,'few',seed))
                        # A fresh GPU fit can differ from V3.7. Compare outcomes and retain both baselines.
                        assert row['replicated']==(row['traces']==old['traces'])
                        drift[app]+=len(trace_set(row)^trace_set(old))
                    passed[app]|=trace_set(row)
            summary[branch+'_'+arm]=dict(files=len(passed['files']),contacts=len(passed['contacts']),
                lost=len(initial_hits-passed['files']),gained=len(passed['files']-initial_hits),
                changed_vs_archive=drift if arm=='new' else None)
    return summary

def live(key,partial=False):
    judges={a:Judge(a) for a in APPS}
    rows=[]
    for a,c,s,m in jobs():
        d=dest(a,c,s,m)
        if partial and not (d/'episode.json').exists():continue
        try:
            q=check((a,a,'both',c,s,m),judges[a],key,episode_dir=d,model_path=checkpoint(s,m,'both'))
        except Exception:
            print(d);raise
        rows.append(q)
    def stats(part):
        out={}
        for m in ['before',*MODES]:
            subset=[r for r in part if r['method']==m]
            if not subset:continue
            ok=[r for r in subset if r['passed']]
            out[m]=dict(hits=len(ok),n=len(subset),reason=dict(Counter(r['reason'] for r in subset)),
                mean_steps=round(mean(r['steps'] for r in ok),3) if ok else None,
                stress=sum(r['id'] in ('swap','retry') for r in ok),
                seeds={s:sum(r['seed']==s for r in ok) for s in SEEDS})
        return out
    primary=[r for r in rows if r['method'] in MODES and r['id'] in {c['id'] for c in CASES}]
    selected={c['id'] for c in lost()}
    regression=[r for r in rows if r['id'] in selected and r['seed']==38 and r['group']=='files']
    if not partial:
        assert len(rows)==79 and len(primary)==48 and len(regression)==33
        assert len({(x['group'],x['id'],x['seed'],x['method']) for x in rows})==len(rows)
    data={a:stats([r for r in primary if r['group']==a]) for a in APPS}
    data['regression']=stats(regression)
    return rows,data

def audit(partial=False):
    key=locked()
    trained=training(key)
    metrics=offline(key)
    rows,device=live(key,partial)
    print('verified',len(rows),'device trials',len(trained),'training runs')
    print('PPO',sum(x.get('episodes',0) for x in trained),sum(x.get('decisions',0) for x in trained))
    for k,v in metrics.items():print(k,v['files'],v['contacts'],'lost',v['lost'],'recovered',v['recovered'])
    print(device)
    extra=prevention(key) if not partial or (ROOT/'prevention'/'results.json').exists() else {}
    print('prevention',extra)
    doc=dict(plan=key,training=trained,offline=metrics,prevention=extra,live=device,rows=rows)
    if not partial:save(ROOT/'verified.json',doc)
    return doc
if __name__=='__main__':audit('--partial' in sys.argv)

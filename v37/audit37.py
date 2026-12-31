"""Recompute task decisions from before/after images, Android counts and the frozen protocol."""
from judge37 import *
from collections import Counter
from safetensors.numpy import load_file
import math,sys
def trained():
    key=lock()
    archive=read37(ROOT/'fit'/'lock.json')
    assert archive['plan']==key and len(archive['models'])==15
    assert all(digest(k)==v for k,v in archive['models'].items())
    assert not set(GOALS)&{c['goal'] for c in CASES}
    assert not set(FEW)&{c[k] for c in CASES for k in ('start','goal')}
    out=[]
    for seed in SEEDS:
        warm=weights(seed,'warm','base')
        assert len(read37(warm.with_suffix('.json'))['steps'])==96
        for m in MODES:
            for version in ('base','few'):
                f=weights(seed,m,version)
                init=warm if version=='base' else weights(seed,m,'base')
                v=read37(f.with_suffix('.json'))
                assert v['states']==(STATES if version=='base' else FEW)
                assert len(v['steps'])==(48 if version=='base' else 24)
                assert any(t['visual_grad']>0 for t in v['steps'])
                if m=='ppo' and version=='base':assert max(t['old_error'] for t in v['steps'])<.025
                a,b=load_file(str(f)),load_file(str(init))
                assert a.keys()==b.keys() and all(np.isfinite(x).all() for x in a.values())
                delta=math.sqrt(sum(float(np.sum((a[n]-b[n])**2)) for n in a if n.startswith('tail.')))
                assert delta>0 and math.isclose(delta,v['delta'],rel_tol=1e-4)
        eps=read37(weights(seed,'ppo','base').parent/'rollouts.json')
        assert len(eps)==256
        for ep in eps:
            rows=ep['steps'];g=ep['goal'];s=rows[0]['state']
            assert g in GOALS and ep['budget']==(s^g).bit_count()+1+int(ep['drop']>=0)
            for i,e in enumerate(rows):
                assert e['state']==s and s in STATES and math.isfinite(e['old']) and e['old']<=0
                a=e['action'];assert 0<=a<=5
                win=a==5 and s==g
                if a!=5 and i!=ep['drop']:s^=1<<a
                assert s==e['after']
                end=i+1==len(rows)
                assert end==(a==5 or i+1==ep['budget'] or s not in STATES)
                assert e['reward']==((1 if win else -1) if end else 0)
            assert win==ep['success']
            adv=value=0
            for e in reversed(rows):
                adv=e['reward']+.97*value-e['value']+.97*.95*adv
                value=e['value']
                assert abs(adv-e['adv'])<1e-5 and abs(adv+value-e['ret'])<1e-5
        out.append(dict(seed=seed,episodes=len(eps),decisions=sum(len(e['steps']) for e in eps),
                          wins=sum(e['success'] for e in eps)))
    return out
def check(job,j,key,*,episode_dir=None,model_path=None):
    group,app,version,c,seed,m=job
    d=folder(group,c,seed,m) if episode_dir is None else episode_dir
    r=read37(d/'episode.json')
    assert (r['group'],r['app'],r['id'],r['seed'],r['method'])==(group,app,c['id'],seed,m)
    assert r['plan']==key and r['checkpoint']==digest(weights(seed,m,version) if model_path is None else model_path)
    assert r['target']==screen(app,c['goal']).as_posix() and j.read(r['target'])==c['goal']
    s=c['start'];events=r['events'];reason='budget';dropped=False;states=[s]
    assert 0<len(events)<=c['budget']
    for i,e in enumerate(events):
        assert reason=='budget'
        assert e['image']==(d/f'{i}.png').as_posix() and j.read(e['image'])==s
        a=e['action'];ps=e['p']
        assert len(ps)==6 and min(ps)>=0 and abs(sum(ps)-1)<1e-5 and a==ps.index(max(ps))
        assert e['requested']==(None if a==5 else centers(app)[a])
        if a==5:
            assert not e['dropped'] and e['executed']==None
            reason='pass' if s==c['goal'] and (c['drop']<0 or dropped) else 'wrong'
        else:
            assert e['dropped']==(i==c['drop'])
            if e['dropped']:
                assert e['executed']==None;dropped=True
            else:
                assert e['executed']==e['requested']
                s^=1<<a
            observed=j.read(d/f'post{i}.png')
            assert observed==s or (s==0 and observed is None),(d,i,s,observed)
            if s not in STATES:reason='exit' if s==0 else 'capacity'
        states.append(s)
    if reason=='budget':assert len(events)==c['budget']
    assert r['reason']==reason and r['success']==(reason=='pass')
    assert r['state']==j.read(d/'end.png') and (r['state']==s or s==0 and r['state']==None)
    ns=read37(d/'evidence.json')
    assert all(n['pkg']==('com.android.contacts' if app=='contacts' else 'com.android.documentsui') for n in ns)
    assert [n['text'] for n in ns if n['id'] in ('title','cliv_name_textview')]==read37(ROOT/'bank'/app/'layout.json')['items']
    assert r['count']==s.bit_count()==next((int(n['text'].split()[0]) for n in ns if n['id'] in ('action_bar_title','selection_count_text')),0)
    return dict(group=group,method=m,id=c['id'],seed=seed,reason=reason,passed=r['success'],steps=len(events),
                states=states,drop=dropped,first=events[0]['action'])
def groupstats(rows):
    scores={}
    for k in DOMAINS:
        x=[r for r in rows if r['group']==k];data={}
        for m in MODES:
            v=[r for r in x if r['method']==m]
            def count(z):return [sum(r['passed'] for r in z),len(z)]
            data[m]=dict(overall=count(v),by_case={c['id']:count([r for r in v if r['id']==c['id']]) for c in CASES},
                   by_seed={str(s):count([r for r in v if r['seed']==s]) for s in SEEDS},
                   stress=count([r for r in v if r['id'] in ('swap','retry')]),fired=sum(r['drop'] for r in v),
                   reasons=dict(Counter(r['reason'] for r in v)))
        paired=Counter()
        for c in CASES:
            for s in SEEDS:
                pair=[r for r in x if r['seed']==s and r['id']==c['id']]
                if len(pair)==2:
                    good=[r['method'] for r in pair if r['passed']]
                    paired['both' if len(good)==2 else good[0] if good else 'neither']+=1
        data['pairs']=dict(paired)
        scores[k]=data
    return scores
def audit(partial=False):
    key=lock();training=trained()
    judges={a:Judge(a) for a in APPS}
    for a,j in judges.items():assert all(j.read(screen(a,s))==s for s in range(1,32))
    rows=[]
    for job in schedule():
        k,a,v,c,s,m=job;d=folder(k,c,s,m)
        if partial and not (d/'episode.json').exists():continue
        try:rows.append(check(job,judges[a],key))
        except Exception:
            print('check failed',d)
            raise
    scores=groupstats(rows)
    print(len(rows),'verified',training)
    for k,v in scores.items():print(k,v['pairs'],[(m,v[m]['overall'],v[m]['reasons']) for m in MODES])
    result=dict(plan=key,training=training,stats=scores,rows=rows)
    if not partial:
        assert len(rows)==72
        write37(ROOT/'verified.json',result)
    return result
if __name__=='__main__':audit('--partial' in sys.argv)

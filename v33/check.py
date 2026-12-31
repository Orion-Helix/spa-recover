"""Reconstruct all metrics, sampled returns, adapter changes and real taps without a GPU."""
from scenes import *
from PIL import Image
from safetensors.numpy import load_file
import numpy as np
import statistics,math
def image_check(path):
    with Image.open(path) as im:
        assert im.size==(720,1280)
        im.verify()
def change(start,end):
    a,b=map(lambda f:load_file(str(f)),[start,end])
    assert set(a)==set(b) and all(np.isfinite(x).all() for x in b.values())
    names=[k for k in b if k.startswith('tail.')]
    assert len(names)==4 and sum(b[k].size for k in names)==61440
    return math.sqrt(sum(float(np.sum((b[k]-a[k])**2)) for k in names))
def advantage(seq):
    acc=0.;nxt=0.
    for s in reversed(seq):
        acc=s['reward']+.97*nxt-s['value']+.97*.95*acc
        nxt=s['value']
        assert abs(acc-s['advantage'])<1e-5 and abs(acc+nxt-s['ret'])<1e-5
        assert s['old']<=0 and math.isfinite(s['old'])
        i,j=divmod(s['index'],24)
        assert s.get('point',s.get('requested'))==[round((j+.5)*30),round((i+.5)*1280/42)]
def main():
    groups_all=groups(True)
    for rows in groups_all.values():
        for r in rows:
            for f in r['images'].values():image_check(f)
    train={p:(r,int(s)) for k in ('train','legacy') for r in groups_all[k] for s,p in r['images'].items()}
    summary=read(ROOT/'metrics.json')
    diagnostics={}
    for seed in plan['seeds']:
        folder=ROOT/str(seed)
        warm=folder/'warm/policy.safetensors'
        for method in ('warm','sft','ppo'):
            d=folder/method
            measured=summary[str(seed)][method]
            assert measured['sha256']==digest(d/'policy.safetensors')
            log=read(d/'train.json')
            if method!='warm':
                assert log['steps']==48 and log['delta']>0
                assert math.isclose(log['delta'],change(warm,d/'policy.safetensors'),rel_tol=.0001)
            for k in ('legacy','known','dev','new'):
                z=read(d/f'{k}.json')
                assert z['metrics']==measured[k]
                calculated=evaluate(groups_all[k],[e['point'] for e in z['decisions']])
                assert calculated['decisions']==z['decisions'] and calculated['episodes']==z['episodes']
                for name,val in calculated['metrics'].items():assert val==measured[k][name]
        traj=read(d/'trajectories.json')
        assert len(traj)==128 and len(log['updates'])==48
        for t in traj:
            advantage(t['steps'])
            sel=0;swapped=False
            for j,s in enumerate(t['steps']):
                row,state=train[s['image']]
                assert sel==s['selected']==state and row['layout']==t['layout']
                sel,submitted,fired=transition(row,sel,t['goal'],s['point'],t['fault'] and not swapped)
                swapped|=fired
                assert sel==s['after'] and fired==s['injected']
                last=j==len(t['steps'])-1
                assert last==(submitted or j==3 or not 56<=s['point'][1]<1178)
                assert s['reward']==((1 if submitted and sel==t['goal'] else -1) if last else -.04)
            assert swapped==t['triggered'] and t['success']==(submitted and sel==t['goal'])
        assert all(r['max_logp_error']<.025 for r in log['collections'])
        diagnostics[seed]=dict(episodes=len(traj),samples=sum(len(t['steps']) for t in traj),
          wins=sum(t['success'] for t in traj),swaps=sum(t['triggered'] for t in traj),
          visual_delta=log['delta'],max_logp_error=max(r['max_logp_error'] for r in log['collections']),
          clipped=sum(u['clip_fraction']>0 for u in log['updates']))
    live={}
    for method in ('sft','ppo'):
        d=ROOT/str(plan['live_seed'])/method
        logs=read(d/'live/episodes.json')
        metrics=read(d/'live/metrics.json')
        assert metrics['checkpoint']==digest(d/'policy.safetensors')
        assert [(r['layout'],r['goal'],r['fault']) for r in logs]==[(i,g,f) for i in plan['live'] for g in goals for f in [False,True]]
        durations=[]
        for ep in logs:
            i=ep['layout'];g=ep['goal'];swapped=False;sel=0
            scene=next(r for r in groups_all['new'] if r['layout']==i)
            assert ep['buttons']==scene['boxes']
            for j,e in enumerate(ep['events']):
                image_check(e['image'])
                durations.append(e['seconds'])
                out=json.loads(e['raw'])
                # The live ADB driver keeps V3.2's intermediate 0..1000 wire format.
                x,y=e['grid_pixel']
                assert out==dict(x=round(x*1000/719),y=round(y*1000/1279))
                pt=[round(out['x']*719/1000),round(out['y']*1279/1000)]
                assert pt==e['requested'] and max(abs(pt[0]-x),abs(pt[1]-y))<=1
                assert control(scene,pt)==control(scene,[x,y])
                sel,done,fired=transition(scene,sel,g,pt,ep['fault'] and not swapped)
                assert fired==(pt!=e['executed'])
                if fired:
                    assert inside(e['executed'],scene['boxes'][f'option-{850-g}'])
                    assert ep['fired_at']==j
                swapped|=fired
                assert e['after']['selected']==sel and bool(e['after']['qty'])==done
            image_check(Path(e['image']).with_name('end.png'))
            s=ep['state']
            assert s==e['after'] and ep['success']==(s['layout']==i and s['qty']==1 and s['cart']==g and s['sku']==f'{i//4}-{g}' and s['price_cents']==6900)
            if ep['recovered']:
                assert swapped and ep['success'] and ep['events'][ep['fixed_at']]['after']['selected']==g
        for key,val in dict(normal=sum(r['success'] for r in logs[::2]),disturbed=sum(r['success'] for r in logs[1::2]),
           triggered=sum(r['fired_at'] is not None for r in logs),recovered=sum(r['recovered'] is True for r in logs),
           paired=sum(a['success'] and b['success'] for a,b in zip(logs[::2],logs[1::2]))).items():assert metrics[key]==val
        live[method]=dict(**metrics,actions=len(durations),median_seconds=statistics.median(durations),
                immediate=sum(bool(r['recovered']) and r['fixed_at']==r['fired_at']+1 for r in logs))
    results=dict(ppo=diagnostics,live=live,retention=read(ROOT/'retention/results.json'))
    dev=ROOT/'device_update'
    if (dev/'train.json').exists():
        extra=read(dev/'train.json')
        data=read(dev/'episodes.json')
        assert len(data)==8 and extra['samples']==sum(len(r['steps']) for r in data)
        for r in data:
            assert r['layout'] in plan['train']
            advantage(r['steps'])
            for s in r['steps']:
                image_check(s['image'])
                assert s['injected']==(s['requested']!=s['executed'])
        assert math.isclose(extra['delta'],change(ROOT/'33/warm/policy.safetensors',dev/'policy.safetensors'),rel_tol=.0001)
        results['device_update']=dict(samples=extra['samples'],delta=extra['delta'],steps=len(extra['updates']),
                 episodes=len(data),wins=sum(r['success'] for r in data),max_logp_error=extra['max_logp_error'])
    write(ROOT/'verified.json',results)
    print(results)
if __name__=='__main__':main()

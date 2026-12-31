"""Independent checks on the action path, frames, outcome and adapter."""
import json, math, sys, hashlib
from pathlib import Path
from PIL import Image
from safetensors import safe_open
out=Path('runs/v32')
def read(p):
    return json.loads((out/p).read_bytes())
def box_hit(pt,bb):
    return bb[0]<=pt[0]<bb[2] and bb[1]<=pt[1]<bb[3]
def png(p):
    with Image.open(p) as im:
        assert im.size==(720,1280)
        im.verify()
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def samples():
    rows=read('demos/samples.json')
    by_image={}
    for row in rows:
        by_image.setdefault(row['image'],[]).append(row)
        assert row['split']==('train' if row['layout']<16 else 'valid')
        d=row['target']
        assert box_hit([round(d['x']*.719),round(d['y']*1.279)],row['box'])
    assert len(rows)==120 and len(by_image)==60
    for p,pair in by_image.items():
        assert {q['goal'] for q in pair}=={350,500} and pair[0]['box']!=pair[1]['box']
    checksums=[png(p) for p in by_image]
    assert len(set(checksums))==60
    return set(checksums)
def trained():
    log=read('train.json')
    assert log['visual_first_grad']>0 and log['language_model_first_grad']>0
    with safe_open(out/'adapter/adapter_model.safetensors',framework='pt') as weights:
        names=list(weights.keys())
        for kind in ('visual','language_model'):
            params=[weights.get_tensor(k) for k in names if kind in k and 'lora_B' in k]
            assert params and all(t.isfinite().all().item() and t.abs().max().item()>0 for t in params)
    for label in ['base',log['best_epoch']]:
        pred=read('valid_'+str(label)+'.json')
        assert len(pred)==24
        count=sum(p['hit'] for p in pred)
        assert count==log['hits_before' if label=='base' else 'best_hits']
    return log
def test():
    train_hash=samples()
    log=trained()
    rows=read('test/episodes.json')
    assert len(rows)==16 and len({(r['layout'],r['goal'],r['fault']) for r in rows})==16
    assert {r['layout'] for r in rows}=={20,21,22,23}
    stats=read('test/metrics.json')
    frame_count=0
    action_count=0
    failures=[]
    for r in rows:
        layout,goal,fault=r['layout'],r['goal'],r['fault']
        swaps=[]
        for t,e in enumerate(r['events']):
            assert t==e['t']
            assert png(e['image']) not in train_hash
            frame_count+=1
            if e['requested'] is None:
                assert r['stop']=='invalid' and e['executed'] is None
                continue
            action_count+=1
            d=json.loads(e['raw'])
            pt=[round(d['x']*719/1000),round(d['y']*1279/1000)]
            assert pt==e['requested']
            if pt!=e['executed']:
                assert fault and box_hit(pt,r['buttons'][f'option-{goal}'])
                assert box_hit(e['executed'],r['buttons'][f'option-{850-goal}'])
                assert e['after']['selected']==850-goal
                swaps.append(t)
        assert swaps==([] if r['fired_at'] is None else [r['fired_at']])
        last=r['state']
        assert r['success']==(last['sku']==f'5-{goal}' and last['qty']==1 and last['price_cents']==6900
                              and last['cart']==goal and last['layout']==layout)
        if r['recovered']:
            assert swaps and r['success'] and 0<r['fixed_at']-swaps[0]<=3
            assert r['events'][r['fixed_at']]['after']['selected']==goal
        if not r['success']:failures.append([layout,goal,fault,r['stop']])
        png(Path(e['image']).with_name('end.png'))
        frame_count+=1
    for k,val in {'normal':sum(r['success'] for r in rows if not r['fault']),
                  'injected':sum(r['success'] for r in rows if r['fault']),
                  'triggered':sum(r['fired_at'] is not None for r in rows),
                  'recovered':sum(r['recovered'] is True for r in rows)}.items():assert stats[k]==val
    # Blindly repeating the first tap can also pass single-injection episodes.
    # Measure whether the very next decision responds to the changed selection.
    idx={(r['layout'],r['goal'],r['fault']):r for r in rows}
    pairs=[]
    for r in rows:
        if not r['fault']:continue
        c=idx[r['layout'],r['goal'],False]
        def hits(ep,t,control):
            if len(ep['events'])<=t:return False
            p=ep['events'][t]['requested']
            return bool(p and box_hit(p,ep['buttons'][control]))
        choice=f"option-{r['goal']}"
        reactive=(hits(c,0,choice) and hits(c,1,'add') and r['fired_at']==0
                  and hits(r,1,choice) and hits(r,2,'add') and r['success'] and c['success'])
        pairs.append(dict(layout=r['layout'],ml=r['goal'],responsive=reactive))
    assert stats['paired']==sum(r['success'] and idx[r['layout'],r['goal'],False]['success']
                                for r in rows if r['fault'])
    print(stats)
    result=dict(frames=frame_count,actions=action_count,failures=failures,adapter_verified=True,
                responsive_pairs=sum(p['responsive'] for p in pairs),pairs=pairs,
                split_and_coordinates_verified=True)
    print(result)
    (out/'checks.json').write_text(json.dumps(result,indent=2))
    for variant in ('extended','calibrated'):
        if not (out/variant/'legacy/metrics.json').exists():continue
        legacy=read(variant+'/legacy/episodes.json')
        scores=read(variant+'/legacy/metrics.json')
        if (out/variant/'recheck.json').exists():
            regression=read(variant+'/recheck.json')
            by_image={(r['goal'],e['image']):r for r in rows for e in r['events']}
            assert len(regression['predictions'])==regression['n']==24
            for p in regression['predictions']:
                row=by_image[p['goal'],p['image']]
                expected=json.loads(p['expected'])
                key='add' if expected['selected']==p['goal'] else f"option-{p['goal']}"
                assert p['hit']==(p['pixels'] is not None and box_hit(p['pixels'],row['buttons'][key]))
            assert regression['hits']==sum(p['hit'] for p in regression['predictions'])
        assert len(legacy)==len({(r['layout'],r['goal'],r['fault']) for r in legacy})==8
        assert len(read('middle/samples.json'))==60
        assert len(read('extended/v31_transfer.json')['predictions'])==12
        evidence=dict(frames=0,actions=0,corrected=0,complete=0)
        for r in legacy:
            goal=r['goal']
            swaps=[]
            for e in r['events']:
                png(e['image'])
                evidence['frames']+=1
                if e['executed'] is None:continue
                d=json.loads(e['raw'])
                assert [round(d['x']*719/1000),round(d['y']*1279/1000)]==e['requested']
                evidence['actions']+=1
                if e['requested']!=e['executed']:
                    assert r['fault'] and e['after']['selected']==850-goal
                    assert box_hit(e['requested'],r['buttons'][f'option-{goal}'])
                    assert box_hit(e['executed'],r['buttons'][f'option-{850-goal}'])
                    swaps.append(e['t'])
            assert swaps==([] if r['fired_at'] is None else [r['fired_at']])
            png(Path(e['image']).with_name('end.png'))
            evidence['frames']+=1
            state=r['state']
            assert r['success']==(state['qty']==1 and state['sku']==f'navy-{goal}'
                                    and state['price_cents']==6900 and state['cart']==goal)
            evidence['complete']+=r['success']
            if r['recovered']:
                assert r['success'] and 0<r['fixed_at']-r['fired_at']<=3
                assert r['events'][r['fixed_at']]['after']['selected']==goal
                evidence['corrected']+=1
        assert scores['normal']+scores['injected']==evidence['complete']
        assert scores['recovered']==evidence['corrected']
        assert scores['triggered']==sum(r['fired_at'] is not None for r in legacy)
        print('Legacy regression',variant,evidence)
        (out/variant/'checks.json').write_text(json.dumps(evidence,indent=2))
if __name__=='__main__':
    if '--samples' in sys.argv:print('distinct screenshots',len(samples()))
    else:test()

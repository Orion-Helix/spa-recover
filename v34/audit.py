"""Offline consistency checks. Also independently read the archived terminal evidence."""
import json,math,statistics,hashlib,re
from pathlib import Path
from PIL import Image
from safetensors.numpy import load_file
import numpy as np
root=Path('runs/v34')
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def point(i):
    y,x=divmod(i,24)
    assert 0<=i<1008
    return [round((x+.5)*45),round((y+.5)*2400/42)]
def image(p):
    with Image.open(p) as im:
        assert im.size==(1080,2400)
        im.verify()
def validate(j):
    p=j['params'];data=read(j['evidence'])
    if j['name']=='ContactsAddContact':
        ok=any(c==p for c in data)
    else:
        assert 'DeskClock' in j['activity']
        if j['name']=='ClockTimerEntry':
            fmt=f"{p['hours']:02d}h {p['minutes']:02d}m {p['seconds']:02d}s"
            desc=f"{p['hours']} hours, {p['minutes']} minutes, {p['seconds']} seconds"
            ok=any(n['text']==fmt or n['desc']==desc for n in data)
        else:
            assert j['name']=='ClockStopWatchRunning'
            ok={'Pause','Lap'}<={n['desc'] for n in data}
    assert float(ok)==j['score']
    return ok
def training(plan):
    result={}
    samples=read(root/'samples.json')
    for row in samples:
        assert 'probe' in Path(row['image']).parts
        image(row['image'])
    for seed in plan['seeds']:
        d=root/str(seed)
        result[seed]={}
        warm=load_file(str(d/'warm/policy.safetensors'))
        for branch in ['sft','ppo']:
            p=d/branch
            t=read(p/'train.json')
            weights=load_file(str(p/'policy.safetensors'))
            delta=math.sqrt(sum(float(np.sum((warm[n]-weights[n])**2)) for n in weights if n.startswith('tail.')))
            assert delta>0 and math.isclose(t['delta'],delta,rel_tol=.0001)
            assert all(np.isfinite(x).all() for x in weights.values())
            assert t['steps']==len(t['log'])==plan['updates'] and max(r['vision_grad'] for r in t['log'])>0
            result[seed][branch]=dict(delta=delta,fit=t['fit'],steps=t['steps'])
        ep=read(d/'ppo/episodes.json')
        assert len(ep)==128
        for e in ep:
            seq=e['steps']
            assert len(e['plan'])>=len(seq)>0
            adv=nxt=0.
            for k in reversed(range(len(seq))):
                r=seq[k]
                assert r['j']==e['plan'][k] and math.isfinite(r['old']) and r['old']<=0
                x,y=point(r['action'])
                l,top,right,b=samples[r['j']]['box']
                hit=l<=x<right and top<=y<b
                if not hit:assert k==len(seq)-1
                assert r['reward']==(-1 if not hit else 1 if k==len(e['plan'])-1 else .03)
                adv=r['reward']+.97*nxt-r['value']+.97*.95*adv
                nxt=r['value']
                assert abs(adv-r['adv'])<1e-5 and abs(adv+nxt-r['ret'])<1e-5
            assert e['win']==(seq[-1]['reward']==1)
        err=max(r['old_error'] for r in t['log'])
        assert err<.01
        result[seed]['ppo'].update(episodes=len(ep),wins=sum(x['win'] for x in ep),
                    decisions=sum(len(x['steps']) for x in ep),max_logp_error=err)
    return result
def check():
    plan=read('v34/plan.json')
    lock=read(root/'protocol.lock.json')
    assert lock['plan']==plan and lock['sha256']==sha('v34/plan.json')
    source=read(root/'source.json')
    assert source['revision']==plan['revision'] and source['serial']=='emulator-5584'
    stats=dict(training=training(plan),live={})
    rows=read(root/'live/episodes.json')
    assert len(rows)==len({(r['method'],r['id']) for r in rows})==24
    for group in ('official','cross','stress'):
        stats['live'][group]={}
        for method in ('sft','ppo'):
            episodes=[r for r in rows if r['method']==method and r['group']==group]
            assert len(episodes)==len(plan[group])
            latencies=[];transcribed=[]
            for ep,spec in zip(episodes,plan[group],strict=True):
                name,cls,params,dpi,budget=spec
                assert [ep[k] for k in ('id','task','params','dpi','budget')]==spec
                assert ep==read(root/'live'/method/name/'episode.json')
                assert ep['checkpoint']==sha(root/str(plan['live_seed'])/method/'policy.safetensors')
                events=ep['events']
                assert len(events)<=budget
                image(ep['end'])
                for i,e in enumerate(events):
                    assert i+1==e['step']
                    if e['kind']=='open':assert e['activity'].startswith('com.android.')
                    if 'image' in e:image(e['image'])
                    if e['kind']=='tap':
                        assert e['point']==point(e['index']) and 0<e['prob']<=1
                        latencies.append(e['seconds'])
                grades=[validate(j) for j in ep['judges']]
                if group=='cross':
                    reads=[e for e in events if e['kind']=='read']
                    match=False
                    if reads:
                        digits=re.sub(r'\D','',reads[0]['raw'])
                        assert digits==reads[0]['digits']
                        match=digits==params['number']
                        if len(grades)==2:
                            actual=''.join(e['skill'] for e in events if e.get('skill','').isdigit())
                            assert actual==digits[-4:].lstrip('0')
                            assert [e['app'] for e in events if e['kind']=='open']==['contacts','clock']
                    transcribed.append(match)
                    ok=grades==[True,True] and match
                else:
                    if ep['judges']:assert ep['judges'][0]['params']==params and ep['judges'][0]['name']==cls
                    ok=grades==[True]
                assert ok==ep['success']
            stats['live'][group][method]=dict(n=len(episodes),wins=sum(e['success'] for e in episodes),
                taps=len(latencies),steps=sum(len(e['events']) for e in episodes),median_ms=round(1000*statistics.median(latencies)),
                exact_ocr=sum(transcribed) if transcribed else None,failed=[e['id'] for e in episodes if not e['success']])
    save(root/'verified.json',stats)
    print(stats)
    return stats
if __name__=='__main__':check()

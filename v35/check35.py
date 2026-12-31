"""Recompute results from screenshots, executed 2D taps, UI evidence and checkpoint hashes."""
from observe import *
from faults import *
import math,statistics,sys,re
from collections import Counter
sys.path.insert(0,'v34')
from audit import image,validate,point,load_file

def trained():
    stats={}
    samples=readj(ROOT/'examples.json')
    for seed in plan['seeds']:
        folder=ROOT/str(seed)
        warm=load_file(str(folder/'warm/policy.safetensors'))
        result={}
        for mode in ['sft','ppo']:
            d=folder/mode
            t=readj(d/'train.json')
            sd=load_file(str(d/'policy.safetensors'))
            assert set(warm)==set(sd) and all(np.isfinite(v).all() for v in sd.values())
            def delta(prefix):
                return math.sqrt(sum(float(np.sum((sd[n]-warm[n])**2)) for n in sd if n.startswith(prefix)))
            vis=delta('tail.');choice=delta('recovery.')
            assert math.isclose(vis,t['delta'],rel_tol=1e-4) and vis>0 and choice>0
            assert len(t['updates'])==plan['updates'] and any(x['visual_grad']>0 for x in t['updates'])
            result[mode]=dict(vision_delta=vis,choice_delta=choice,fit=t['fit'])
        eps=readj(d/'episodes.json')
        assert len(eps)==128
        for ep in eps:
            assert ep['goal'] in plan['train_goals']
            assert ep['steps'][0]['state']=='home'
            prev=None
            for r in ep['steps']:
                if prev:assert r['state']==prev['after']
                assert samples[r['index']]==[r['state'],ep['goal']]
                assert r['point']==(None if r['action']==3 else point(r['grid']))
                assert r['old']<=0 and math.isfinite(r['old'])
                prev=r
            assert ep['win']==(prev['action']==3 and prev['state']==ep['goal'])
            adv=v=0.
            for r in reversed(ep['steps']):
                adv=r['reward']+.97*v-r['value']+.97*.95*adv
                v=r['value']
                assert abs(r['adv']-adv)<1e-5 and abs(r['ret']-adv-v)<1e-5
        err=max(x['old_error'] for x in t['updates'])
        assert err<.01
        result['ppo'].update(episodes=len(eps),actions=sum(len(ep['steps']) for ep in eps),
           wins=sum(ep['win'] for ep in eps),fired=sum(ep['fired'] for ep in eps),max_log_error=err)
        stats[seed]=result
    return stats
def onscreen(node):
    l,t,r,b=node['box']
    return max(l,0)<min(r,1080) and max(t,0)<min(b,2400)
def confirm_proof(e,path):
    proof=readj(path/f"proof{e['t']}.json")
    field=next((n['text'] for n in proof if n['id']=='timer_setup_time'),None)
    watch=any(n['id']=='stopwatch_time_text' for n in proof)
    assert e['proof']==dict(field=field,watch=watch)
    # DeskClock's pager retains offscreen neighbors in the accessibility tree.
    visible={n['id'] for n in proof if onscreen(n)}
    if e['visible'] is None:
        assert 'stopwatch_time_text' in visible and 'timer_setup_time' not in visible
    else:
        assert 'timer_setup_time' in visible and 'stopwatch_time_text' not in visible
        assert re.sub(r'\D','',field).lstrip('0')==e['visible']
def check_ep(r,reader):
    case=next(c for c in plan['cases'] if c['id']==r['id'])
    d=ROOT/'live'/r['method']/r['id']/r['condition']
    assert r==readj(d/'episode.json')
    assert r['goal']==case['digits'] and r['checkpoint']==sha(ROOT/str(plan['device_seed'])/r['method']/'policy.safetensors')
    if 'name' in case:
        ok=validate(r['contact'])
        for e in r['prefix']:
            if 'image' in e:image(e['image'])
            if e['op']=='tap':assert e['point']==point(e['index'])
        last=r['prefix'][-1]
        assert last['op']=='read' and re.sub(r'\D','',last['raw'])==last['digits']
        assert r['policy_target']==last['digits'][-4:].lstrip('0')
        ok=ok and last['digits']==case['number']
    else:
        assert r['policy_target']==case['digits']
        ok=True
    events=r['events']
    assert 0<len(events)<=plan['timer_budget']
    seen=set()
    for j,e in enumerate(events):
        assert j==e['t']
        with Image.open(e['image']) as im:assert reader.read(im)==e['visible']
        if j>0 and events[j-1]['fault']:confirm_proof(e,d)
        probs=e['action_probs']
        assert abs(sum(probs)-1)<1e-5
        action=['append','erase','timer','finish'][probs.index(max(probs))]
        assert e['action']==action
        assert e['skill']==(candidate(e['visible'],r['policy_target']) if action=='append' else action)
        if action=='finish':
            assert e['point'] is None and e['executed']==[] and j==len(events)-1
            continue
        pt=e['point']
        assert pt==point(e['index'])
        if not 100<=pt[1]<2044:
            assert r['stop']=='outside test area' and e['executed']==[]
            continue
        taps,f=intervention(case,e['visible'],pt,seen) if r['condition']=='fault' else ([pt],None)
        if f:seen.add(f['position'])
        assert e['executed']==taps and f==e['fault']
    assert r['faults']==assess(events,r['goal'])
    image(d/'end.png')
    p=r['timer']['params']
    assert f"{p['hours']:02d}{p['minutes']:02d}{p['seconds']:02d}".lstrip('0')==r['goal']
    success=validate(r['timer']) and ok and r['stop']=='finish'
    if success:
        assert any(n['id']=='timer_setup_time' and onscreen(n) for n in readj(r['timer']['evidence']))
        with Image.open(d/'end.png') as im:assert reader.read(im)==r['goal']
    assert success==r['success']
    assert r['recovered']==(success and r['condition']=='fault' and len(seen)==len(case['faults']) and
        all(f['verified'] and f['restored'] is not None for f in r['faults']))
def main():
    assert readj(ROOT/'protocol.lock.json')==dict(sha=sha('v35/plan.json'),plan=plan)
    catalog()
    runs=readj(ROOT/'live/episodes.json')
    reader=Reader()
    result=dict(training=trained(),live={})
    for r in runs:check_ep(r,reader)
    print('audited',len(runs),flush=True)
    if '--partial' in sys.argv:return
    assert len(runs)==len(set((r['method'],r['id'],r['condition']) for r in runs))==32
    for method in ('sft','ppo'):
        rows=[r for r in runs if r['method']==method]
        normal={r['id']:r for r in rows if r['condition']=='clean'}
        failed=[r for r in rows if r['condition']=='fault']
        assert len(normal)==len(failed)==8
        fs=[f for r in failed for f in r['faults']]
        costs=[f['recovery_actions'] for f in fs if f['restored'] is not None]
        paired=sum(r['recovered'] and normal[r['id']]['success'] for r in failed)
        # At the same intended position the clean next decision should differ from the corrective one.
        pairs=[]
        for r in failed:
            clean=normal[r['id']]['events']
            for f in r['faults']:
                k=f['position']
                next_clean=next((e['skill'] for e in clean if e['visible']==r['goal'][:k]),None)
                pairs.append(dict(id=r['id'],kind=f['kind'],clean=next_clean,fault=f['first_response'],
                    changed=bool(next_clean and f['appropriate'] and next_clean!=f['first_response'])))
        result['live'][method]=dict(normal=sum(r['success'] for r in normal.values()),
            disturbed=sum(r['success'] for r in failed),recovered=sum(r['recovered'] for r in failed),
            paired=paired,expected=sum(len(c['faults']) for c in plan['cases']),fired=len(fs),
            verified=sum(f['verified'] for f in fs),restored=len(costs),
            first_correct=sum(f['appropriate'] and f['verified'] for f in fs),
            changed=sum(p['changed'] for p in pairs),pairs=pairs,mean_cost=statistics.mean(costs) if costs else None,
            clean_decisions=sum(len(r['events']) for r in normal.values()),
            disturbed_decisions=sum(len(r['events']) for r in failed),
            cross=sum(r['recovered'] for r in failed if r['prefix']),
            reasons=dict(Counter(r['id'] for r in failed if not r['recovered'])))
        print(method,result['live'][method])
    writej(ROOT/'verified.json',result)
    return result
if __name__=='__main__':main()

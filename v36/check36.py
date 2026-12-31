"""Offline verification independent of the Android worker and the live success flag."""
from screen36 import *
from metrics36 import evaluate,summary
import re,json
sys.path.insert(0,'v34')
from audit import validate
def screen(p,h):
    with Image.open(p) as im:
        assert im.size==(1080,h)
        im.load()
        return state(im)
def audit(r,c,cond,m):
    folder=location(c,cond,m)
    h=c['height'];b=geometry(h)
    assert (r['id'],r['seed'],r['condition'],r['method'])==(c['id'],c['seed'],cond,m)
    assert r['plan']==sha(ROOT36/'plan.json') and r['checkpoint']==sha(checkpoint(c['seed'],m))
    events=r['events'];goals=c['goals'].copy()
    assert len(events)<=c['budget']
    contact_ok=True
    if 'name' in c:
        for x in r['prefix']:
            if 'image' in x:
                with Image.open(x['image']) as im:
                    assert im.size==(1080,2400)
                    im.verify()
            if x['op']=='tap':assert point(x['index'],2400)==x['point']
        if r.get('contact'):assert r['contact']['params']==dict(name=c['name'],number=c['number'])
        if not events:
            assert not r['success'] and r['stop']=='contact'
            return evaluate(r,c)
        assert validate(r['contact'])
        last=r['prefix'][-1]
        assert last['op']=='read' and last['digits']==re.sub(r'\D','',last['raw'])
        goals[0]=last['digits'][-4:].lstrip('0')
        contact_ok=last['digits']==c['number']
    else:assert r['prefix']==[]
    assert screen(folder/'end.png',h)==r['end']
    s=0;seen=set();menus=set();grades=0;reason='budget'
    for i,e in enumerate(events):
        assert reason=='budget' and s<len(goals)
        assert e['goal']==goals[s] and e['stage']==s
        p=folder/f'{i:02}.png'
        assert p.as_posix()==e['image']
        v=screen(p,h)
        assert v==e['visible']
        before=v
        if e['menu']:
            before=screen(folder/f'before{i}.png',h)
            e['prior']=before
        assert e['menu']==(menu_due(c,s,before,menus) if cond=='stress' else None)
        if e['menu']:menus.add(s)
        req=e['point']
        if v in ('MENU','UNKNOWN'):
            assert req==None and e['fault']==None
            if v=='MENU':assert e['skill']=='back' and e['executed']==['BACK']
            else:
                assert e['skill']=='unreadable' and not e['executed']
                reason='read'
            continue
        ps=e['probs']
        assert len(ps)==4 and all(0<=x<=1 for x in ps) and abs(sum(ps)-1)<1e-5
        a=ps.index(max(ps))
        assert e['action']==['append','erase','timer','finish'][a]
        assert e['skill']==(goals[s][len(v or '')%len(goals[s])] if a==0 else e['action'])
        if a==3:
            assert not e['executed'] and not e['fault'] and req==None
            judge=r['grades'][grades];grades+=1
            assert judge['evidence']==(folder/f'stage{s}.json').as_posix()
            prm=judge['params']
            assert judge['name']=='ClockTimerEntry'
            assert ''.join(str(prm[k]).zfill(2) for k in ['hours','minutes','seconds'])==c['goals'][s].zfill(6)
            if not validate(judge) or v!=c['goals'][s]:
                reason='grade';continue
            nodes=readj(judge['evidence'])
            assert any(n['id']=='timer_setup_time' and re.sub(r'\D','',n['text']).lstrip('0')==v and
                       n['box'][0]<1080 and n['box'][2]>0 and n['box'][1]<h and n['box'][3]>0 for n in nodes)
            s+=1
            if s==len(goals):reason='pass' if contact_ok else 'contact'
            continue
        assert req==point(e['index'],h)
        if not 92<=req[1]<h-330 or hit(b,req)=='menu':
            assert not e['executed'] and not e['fault']
            reason='outside';continue
        taps,f=perturb(c,s,v,req,b,seen) if cond=='stress' else ([req],None)
        if f:seen.add((s,f['pos']))
        assert e['executed']==taps and e['fault']==f
    assert grades==len(r['grades'])
    assert reason==r['stop'] and (reason=='pass')==r['success']
    if reason=='pass':assert r['end']==c['goals'][-1]
    if reason=='budget':assert len(events)==c['budget']
    return evaluate(r,c)
def main(partial=False):
    plan=locked()
    rows=[]
    for c,cond,m in schedule(plan):
        path=location(c,cond,m)/'episode.json'
        if partial and not path.exists():continue
        try:rows.append(audit(readj(path),c,cond,m))
        except Exception:
            print(path)
            raise
    result=dict(plan=sha(ROOT36/'plan.json'),stats=summary(rows),rows=rows)
    print(len(rows),'verified')
    for cond,v in result['stats'].items():
        print(cond,v['pairs'])
        for m in METHODS:print(m,v[m]['total'],v[m]['tasks'])
    if not partial:
        assert len(rows)==72
        writej(ROOT36/'verified.json',result)
    return result
if __name__=='__main__':main('--partial' in sys.argv)

"""Recovery requires visible damage, followed by an actual correct prefix. Failed chains stay in the denominator."""
from spec36 import *
from statistics import mean
from collections import Counter
def evidence(r,c):
    ev=r['events']
    result=[]
    def before(i):
        if i==len(ev):return r['end']
        return ev[i].get('prior',ev[i]['visible'])
    for i,e in enumerate(ev):
        s=e['stage'];g=c['goals'][s]
        if e['menu']:
            ok=e['visible']=='MENU'
            result.append(dict(step=i,kind='menu',confirmed=ok,first=ok and e['skill']=='back',
                moves=1 if ok and e['skill']=='back' and before(i+1)==g[:e['menu']] else None))
        f=e.get('fault')
        if f:
            pos=f['pos']
            ok=before(i+1)==f['expect']
            skill=g[pos-1] if f['kind']=='drop' else 'erase'
            first=bool(ok and i+1<len(ev) and ev[i+1]['skill']==skill)
            moves=None
            for j in range(i+1,len(ev)+1):
                text=before(j)
                if ok and text and len(text)>=pos and g.startswith(text):
                    moves=j-i-1
                    break
                if j<len(ev) and (ev[j]['fault'] or ev[j]['stage']!=s or ev[j]['skill']=='finish'):break
            result.append(dict(step=i,kind=f['kind'],confirmed=ok,first=first,moves=moves))
    return result
def evaluate(r,c):
    events=r['events']
    proof=evidence(r,c)
    needed=len(c['menus'])+len(c['errors']) if r['condition']=='stress' else 0
    valid=r['success'] and len(proof)==needed and all(f['moves']!=None for f in proof)
    b=geometry(c['height'])
    misses=[i for i,e in enumerate(events) if e['point'] and hit(b,e['point'])!=e['skill']]
    return dict(id=r['id'],method=r['method'],seed=r['seed'],condition=r['condition'],height=c['height'],
        passed=valid,completed=r['success'],reason=r['stop'] if not r['success'] or valid else 'incomplete',
        cost=len(events),budget=c['budget'],spare=c['budget']-len(events),minimum=c['minimum'],
        stages=sum(j['score']==1 for j in r['grades']),planned=needed,proof=proof,misses=misses)
def group(rows):
    def count(a):return [sum(bool(v) for v in a),len(a)]
    proof=[f for row in rows for f in row['proof']]
    ok=[r for r in rows if r['passed']]
    out=dict(pass_rate=count([r['passed'] for r in rows]),completion=count([r['completed'] for r in rows]),
        reasons=dict(Counter(r['reason'] for r in rows)),actions=sum(r['cost'] for r in rows),
        passed_mean=round(mean(r['cost'] for r in ok),3) if ok else None,
        planned=sum(r['planned'] for r in rows),confirmed=sum(p['confirmed'] for p in proof),
        misses=sum(len(r['misses']) for r in rows))
    for label,menu in [('popups',True),('edits',False)]:
        fired=[p for p in proof if p['confirmed'] and (p['kind']=='menu')==menu]
        moves=[p['moves'] for p in fired if p['moves']!=None]
        out[label]=dict(first=count([p['first'] for p in fired]),recovered=[len(moves),len(fired)],
                      mean_moves=round(mean(moves),3) if moves else None)
    return out
def summary(rows):
    data={}
    for cond in ('clean','stress'):
        pairs={}
        for r in rows:
            if r['condition']==cond:pairs.setdefault((r['id'],r['seed']),{})[r['method']]=r
        cnt=Counter();both=[]
        for p in pairs.values():
            if len(p)!=2:continue
            who=[m for m in METHODS if p[m]['passed']]
            cnt['+'.join(who) or 'neither']+=1
            if len(who)==2:both.append(p)
        d=dict(pairs=dict(cnt),matched_cost={m:round(mean(p[m]['cost'] for p in both),3) if both else None for m in METHODS})
        for m in METHODS:
            x=[p[m] for p in pairs.values() if m in p]
            d[m]=dict(total=group(x),unseen=group([r for r in x if r['height']!=2400]),
               seeds={str(s):group([r for r in x if r['seed']==s])['pass_rate'] for s in SEEDS},
               tasks={t[0]:group([r for r in x if r['id']==t[0]])['pass_rate'] for t in TASKS})
        data[cond]=d
    return data

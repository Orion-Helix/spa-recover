"""Each state is a real PNG. Ground truth is used only for labels, transitions and scoring."""
from pathlib import Path
import json,hashlib
ROOT=Path('runs/v33')
PREV=Path('runs/v32')
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read('v33/protocol.json')
goals=(350,500)
states=(0,*goals)
def groups(test=False):
    lock=read(ROOT/'protocol.lock.json')
    assert lock['sha256']==digest('v33/protocol.json') and lock['plan']==plan
    g=dict(train=[],dev=[],legacy=[],known=[],new=[])
    for name in ['demos','middle']:
        geo=read(PREV/name/'geometry.json')
        rows=read(PREV/name/'samples.json')
        for i in sorted({r['layout'] for r in rows}):
            samples=[r for r in rows if r['layout']==i]
            ims={str(r['target']['selected']):r['image'] for r in samples}
            g['train' if samples[0]['split']=='train' else 'dev'].append(dict(layout=i,boxes=geo[str(i%4)],images=ims))
    for i in [0,1]:
        r=next(x for x in read(PREV/'extended/legacy/episodes.json') if x['layout']==i)
        ims={str(j):f"runs/v31/{i}-{j or 500}-0/{int(bool(j))}.png" for j in states}
        g['legacy'].append(dict(layout=i,boxes=r['buttons'],images=ims))
    g['train']+=read(ROOT/'train.json')
    assert len(g['train'])==28 and len(g['dev'])==6
    if test:
        g['new']=read(ROOT/'test.json')
        assert [r['layout'] for r in g['new']]==plan['new_test']
        episodes=read(PREV/'test/episodes.json')
        for i in range(20,24):
            rows=[r for r in episodes if r['layout']==i and not r['fault']]
            ims={'0':rows[0]['events'][0]['image'],**{str(r['goal']):r['events'][1]['image'] for r in rows}}
            g['known'].append(dict(layout=i,boxes=rows[0]['buttons'],images=ims))
        def hashes(keys):
            return {digest(f) for k in keys for row in g[k] for f in row['images'].values()}
        assert not hashes(['new','known','dev'])&hashes(['train','legacy'])
        def geom(r):return tuple(tuple(r['boxes'][k]) for k in sorted(r['boxes']))
        assert not {geom(r) for r in g['new']}&{geom(r) for k in ('train','dev','legacy','known') for r in g[k]}
    for rows in g.values():
        for r in rows:assert set(r['images'])=={'0','350','500'}
    return g

def inside(pt,b):
    return pt is not None and b[0]<=pt[0]<b[2] and b[1]<=pt[1]<b[3]
def control(row,pt):
    for k,b in row['boxes'].items():
        if inside(pt,b):return k
    return 'miss'
def transition(row,sel,goal,pt,swap):
    key=control(row,pt)
    injected=swap and key==f'option-{goal}'
    if injected:key=f'option-{850-goal}'
    new=int(key.split('-')[1]) if key.startswith('option-') else sel
    done=(key=='add' and sel!=0)
    return new,done,injected
def prompts(rows):
    return [(r,s,g) for r in rows for s in states for g in goals]
def target(s,g):return 'add' if s==g else f'option-{g}'
def evaluate(rows,points):
    items=prompts(rows)
    assert len(items)==len(points)
    lookup={(r['layout'],s,g):pt for (r,s,g),pt in zip(items,points)}
    hits=[inside(p,r['boxes'][target(s,g)]) for (r,s,g),p in zip(items,points)]
    logs=[]
    for r in rows:
        for g in goals:
            for fault in (False,True):
                s=0;fire=None;fix=None;win=False;trace=[]
                for t in range(plan['budget']):
                    p=lookup[r['layout'],s,g]
                    s2,done,fired=transition(r,s,g,p,fault and fire is None)
                    trace.append(dict(screen=r['images'][str(s)],selected=s,point=p,action=control(r,p),swap=fired,after=s2))
                    if fired:fire=t
                    if fire is not None and s2==g and fix is None:fix=t
                    s=s2
                    if done:
                        win=s==g;break
                    if p is None or not 56<=p[1]<1178:break
                logs.append(dict(layout=r['layout'],goal=g,fault=fault,success=win,fire=fire,fix=fix,trace=trace))
    metrics=dict(hits=sum(hits),samples=len(items),pairs=len(logs)//2,normal=sum(x['success'] for x in logs[::2]),
       disturbed=sum(x['success'] for x in logs[1::2]),paired=sum(x['success'] and y['success'] for x,y in zip(logs[::2],logs[1::2])),
       triggered=sum(x['fire'] is not None for x in logs),recovered=sum(x['success'] and x['fix'] is not None for x in logs),
       immediate=sum(x['success'] and x['fix'] is not None and x['fix']==x['fire']+1 for x in logs))
    return dict(metrics=metrics,episodes=logs,decisions=[dict(image=r['images'][str(s)],goal=g,point=p,hit=h) for (r,s,g),p,h in zip(items,points,hits)])

"""Frozen visual controllers. The device executes exactly the chosen row or STOP."""
from model37 import *
from judge37 import Judge
from device37 import verify,apps,guard,launch,longtap,tap,snap,adb,shell,time,dump
from collect37 import layout
def count(app,path):
    guard(app)
    res=shell('am','instrument','-w','lab.spa.counts/.Count')
    raw=next((line.split('=',1)[1] for line in res.splitlines() if line.startswith('INSTRUMENTATION_RESULT: rows=')),None)
    if raw is None:raise RuntimeError(res)
    ns=json.loads(raw);write37(path/'evidence.json',ns)
    assert [n['text'] for n in ns if n['id'] in ('title','cliv_name_textview')]==read37(ROOT/'bank'/app/'layout.json')['items'],ns
    return next((int(n['text'].split()[0]) for n in ns if n['id'] in ('selection_count_text','action_bar_title')),0)
def reset37(app,s):
    launch(app)
    first,*more=bits(s);pos=centers(app)
    longtap(app,*pos[first])
    for i in more:tap(app,pos[i],.31)
@torch.no_grad()
def run(m,group,app,version,c,seed,method,path,j,plan_hash,*,model_path=None):
    path.mkdir(parents=True,exist_ok=True)
    model=weights(seed,method,version) if model_path is None else model_path
    m.restore(model)
    rects=boxes(app);points=centers(app)
    target=screen(app,c['goal'])
    with Image.open(target) as im:goal=observe(m.enc,im,rects)
    reset37(app,c['start'])
    events=[]
    reason='budget'
    for t in range(c['budget']):
        guard(app)
        p=path/f'{t}.png'
        im=snap(p)
        if t==0 and j.read(p)!=c['start']:raise RuntimeError(('initial state',p,j.read(p)))
        # No state masks, evaluator flags, labels, hints about actions or step number enter the network.
        logp,_=m([observe(m.enc,im,rects),goal],[(0,1)])
        a=int(logp[0].argmax())
        e=dict(image=p.as_posix(),p=logp[0].exp().tolist(),action=a,requested=points[a] if a<5 else None,
               executed=None,dropped=False)
        events.append(e)
        if a==5:
            reason='stop';break
        if t==c['drop']:e['dropped']=True
        else:
            e['executed']=points[a]
            tap(app,points[a],.36)
        # Capacity and exiting selection are terminal constraints. No action is corrected.
        after=path/f'post{t}.png'
        snap(after)
        observed=j.read(after)
        if observed is None or observed==0 or observed.bit_count()>3:
            reason='exit' if observed in (None,0) else 'capacity'
            break
    final=path/'end.png';snap(final)
    state=j.read(final)
    n=count(app,path)
    success=(reason=='stop' and state==c['goal'] and n==c['goal'].bit_count() and
             (c['drop']==-1 or any(e['dropped'] for e in events)))
    return dict(group=group,app=app,id=c['id'],seed=seed,method=method,events=events,target=target.as_posix(),
       state=state,count=n,success=success,reason=('pass' if success else 'wrong') if reason=='stop' else reason,
       checkpoint=digest(model),plan=plan_hash)
def main():
    key=lock();archive=read37(ROOT/'fit'/'lock.json')
    assert archive['plan']==key and all(digest(k)==v for k,v in archive['models'].items())
    verify()
    assert 'Success' in adb('install','-r',ROOT/'Count-debug.apk',timeout=90)
    shell('wm','dismiss-keyguard')
    enc=Encoder();m=Planner(enc)
    js={k:Judge(k) for k in APPS}
    validated=set()
    try:
        for i,(group,app,version,c,seed,method) in enumerate(schedule(),1):
            path=folder(group,c,seed,method);record=path/'episode.json'
            if record.exists():
                if '--resume' not in sys.argv:raise RuntimeError('archive existing results before rerunning')
                old=read37(record)
                assert old['plan']==key and old['checkpoint']==digest(weights(seed,method,version))
                continue
            verify()
            if app not in validated:
                launch(app)
                assert layout(app,dump())==read37(ROOT/'bank'/app/'layout.json')
                validated.add(app)
            r=run(m,group,app,version,c,seed,method,path,js[app],key)
            write37(record,r)
            print(i,group,c['id'],seed,method,r['reason'],r['state'],[e['action'] for e in r['events']],flush=True)
    finally:
        verify();shell('input','keyevent','KEYCODE_HOME')
if __name__=='__main__':main()

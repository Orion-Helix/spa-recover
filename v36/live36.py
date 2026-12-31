"""One-shot matched trials. Run with awenv, using a separate CUDA worker."""
from screen36 import *
from probe36 import capture,resize
from live35 import (prefix,Worker,shutil,os,subprocess,base64,json,Env,prepare,clk,score,
                    verify,guard,shell,adb,start,time,sys)
class Agent(Worker):
    def __init__(self):
        py=os.environ.get('SPA_MODEL_PYTHON',shutil.which('python'))
        self.p=subprocess.Popen([py,'-u','v36/worker36.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
        if self.p.stdout.readline().strip()!='READY':raise RuntimeError('worker initialization')
    def action(self,path,goal,method):
        return json.loads(self.call(dict(image=base64.b64encode(path.read_bytes()).decode(),
                                     target=goal,method=method,seed=self.seed)))
def params(g):
    f=g.zfill(6)
    return dict(hours=int(f[:2]),minutes=int(f[2:4]),seconds=int(f[4:]))
def episode(w,c,cond,m):
    path=location(c,cond,m);path.mkdir(parents=True,exist_ok=True)
    w.seed=c['seed'];h=c['height'];b=geometry(h);env=Env()
    r=dict(id=c['id'],seed=w.seed,condition=cond,method=m,checkpoint=sha(checkpoint(w.seed,m)),
           events=[],grades=[],prefix=[],stop='budget',success=False,plan=sha(ROOT36/'plan.json'))
    verify()
    goals=c['goals'].copy()
    if 'name' in c:
        resize(2400)
        steps,judge,num=prefix(w,m,c,env,path)
        r.update(prefix=steps,contact=judge)
        if not judge or judge['score']!=1 or not num or len(num)!=10 or not num[-4:].lstrip('0'):
            r['stop']='contact';return r
        goals[0]=num[-4:].lstrip('0')
        resize(h)
    tasks=[clk.ClockTimerEntry(params(g)) for g in c['goals']]
    # Initialize all judges before the chain; never reset the clock between goals.
    for task in tasks:prepare(task,env)
    start('clock')
    seen=set();menus=set();s=0
    for t in range(c['budget']):
        guard('clock')
        p=path/f'{t:02}.png'
        im=capture(p,h)
        menu=menu_due(c,s,state(im),menus) if cond=='stress' else None
        if menu:
            menus.add(s)
            p.rename(path/f'before{t}.png')
            shell('input','tap',*center(b['menu']));time.sleep(.24)
            capture(p,h)
        a=w.action(p,goals[s],m)
        e=dict(stage=s,goal=goals[s],menu=menu,image=p.as_posix(),**a,executed=[],fault=None)
        r['events'].append(e)
        if a['skill']=='unreadable':
            r['stop']='read';break
        if a['skill']=='back':
            shell('input','keyevent','BACK');time.sleep(.19)
            e['executed']=['BACK'];continue
        if a['skill']=='finish':
            judge=score(tasks[s],env,path,'stage'+str(s))
            r['grades'].append(judge)
            if judge['score']!=1 or a['visible']!=c['goals'][s]:
                r['stop']='grade';break
            s+=1
            if s==len(goals):
                r['success']='name' not in c or num==c['number']
                r['stop']='pass' if r['success'] else 'contact'
                break
            continue
        pnt=a['point']
        if not 92<=pnt[1]<h-330 or hit(b,pnt)=='menu':
            r['stop']='outside';break
        taps=[pnt]
        if cond=='stress':
            taps,f=perturb(c,s,a['visible'],pnt,b,seen)
            if f:seen.add((s,f['pos']));e['fault']=f
        for i,pt in enumerate(taps):
            if i:time.sleep(.11);guard('clock')
            shell('input','tap',*pt)
            e['executed'].append(pt)
        time.sleep(.39 if a['skill']=='timer' else .17)
    r['end']=state(capture(path/'end.png',h))
    return r
def main():
    plan=locked();verify()
    shell('wm','density','reset');shell('wm','dismiss-keyguard')
    assert 'Success' in adb('install','-r',Path('runs/v34/Observer-debug.apk'),timeout=90)
    w=Agent();current=None
    try:
        for n,(c,cond,m) in enumerate(schedule(plan),1):
            p=location(c,cond,m)/'episode.json'
            if p.exists():
                if '--resume' not in sys.argv:raise RuntimeError('Archive existing trials first')
                assert readj(p)['plan']==sha(ROOT36/'plan.json')
                continue
            if current!=c['height']:
                current=c['height'];resize(current)
            r=episode(w,c,cond,m)
            writej(p,r)
            print(n,c['id'],w.seed,cond,m,r['stop'],len(r['events']),
                  ' '.join(str(e['skill']) for e in r['events']),flush=True)
    finally:
        resize(2400);shell('input','keyevent','KEYCODE_HOME');w.close()
if __name__=='__main__':main()

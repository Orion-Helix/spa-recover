"""Paired V3.5 evaluation. Run with local/awenv/Scripts/python.exe."""
from faults import *
import sys,shutil,subprocess,base64
sys.path.insert(0,'v34')
from world import *
from live import Worker
from core35 import ROOT,plan,sha

class RecoveryWorker(Worker):
    def __init__(self):
        py=os.environ.get('SPA_MODEL_PYTHON',shutil.which('python'))
        self.p=subprocess.Popen([py,'-u','v35/policy35.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
        if self.p.stdout.readline().strip()!='READY':raise RuntimeError('worker initialization')
    def action(self,path,goal,method):
        return json.loads(self.call(dict(image=base64.b64encode(path.read_bytes()).decode(),target=goal,method=method)))

def prefix(worker,method,case,env,folder):
    params=dict(name=case['name'],number=case['number'])
    c=ct.ContactsAddContact(params)
    prepare(c,env);start('contacts')
    events=[dict(op='open',app='contacts')]
    for k in ['create','phone','save']:
        p=folder/(k+'.png')
        snap(p);a=worker.action(p,k,method)
        tap('contacts',a['point'],.8 if k in ['create','save'] else .32)
        events.append(dict(op='tap',image=p.as_posix(),**a))
        if k!='save':
            if 'ContactEditorActivity' not in active():return events,None,None
            s=params['name' if k=='create' else 'number']
            type_text('contacts',s)
            events.append(dict(op='type',text=s))
    time.sleep(.35)
    result=score(c,env,folder,'contact')
    if 'QuickContactActivity' not in active():return events,result,None
    p=folder/'detail.png';snap(p)
    ocr=worker.action(p,'read',method)
    num=re.sub(r'\D','',ocr['raw'])
    events.append(dict(op='read',image=p.as_posix(),digits=num,**ocr))
    return events,result,num
def get_timer(env,folder,i):
    env.get_state()
    save(folder/f'proof{i}.json',env.last)
    field=next((n['text'] for n in env.last if n['id']=='timer_setup_time'),None)
    return dict(field=field,watch=any(n['id']=='stopwatch_time_text' for n in env.last))
def run_one(worker,method,case,condition):
    path=ROOT/'live'/method/case['id']/condition
    path.mkdir(parents=True,exist_ok=True)
    g=case['digits'];desired=g.zfill(6)
    ckpt=ROOT/str(plan['device_seed'])/method/'policy.safetensors'
    env=Env()
    r=dict(id=case['id'],method=method,condition=condition,goal=g,checkpoint=sha(ckpt),
          prefix=[],events=[],faults=[],success=False,recovered=False)
    verify()
    if 'name' in case:
        ev,contact,number=prefix(worker,method,case,env,path)
        r.update(prefix=ev,contact=contact)
        if not number or len(number)!=10 or not number[-4:].lstrip('0'):
            r['stop']='contact or OCR failure'
            save(path/'episode.json',r)
            return r
        visible_goal=number[-4:].lstrip('0')
    else:visible_goal=g
    r['policy_target']=visible_goal
    t=clk.ClockTimerEntry(dict(hours=int(desired[:2]),minutes=int(desired[2:4]),seconds=int(desired[4:])))
    prepare(t,env)
    start('clock')
    events=r['events'];seen=set()
    reason='budget'
    for step in range(plan['timer_budget']):
        guard('clock')
        p=path/f'{step:02}.png';snap(p)
        act=worker.action(p,visible_goal,method)
        e=dict(t=step,image=p.as_posix(),**act,executed=[],fault=None)
        if events and events[-1].get('fault'):
            e['proof']=get_timer(env,path,step)
        events.append(e)
        if act['action']=='finish':
            reason='finish';break
        point=act['point']
        if not 100<=point[1]<2044:
            reason='outside test area';break
        taps=[point];fault=None
        if condition=='fault':taps,fault=intervention(case,act['visible'],point,seen)
        if fault:
            seen.add(fault['position']);e['fault']=fault
        for i,pt in enumerate(taps):
            guard('clock')
            shell('input','tap',*pt)
            e['executed'].append(pt)
            if i+1<len(taps):time.sleep(.13)
        time.sleep(.55 if act['skill']=='timer' or (fault and fault['kind']=='switch') else .26)
    r['stop']=reason
    snap(path/'end.png')
    judge=score(t,env,path,'timer')
    r['timer']=judge
    r['faults']=assess(events,g)
    r['success']=bool(reason=='finish' and judge['score']==1 and ('name' not in case or
             (r['contact']['score']==1 and r['prefix'][-1]['digits']==case['number'])))
    r['recovered']=bool(condition=='fault' and r['success'] and len(r['faults'])==len(case['faults'])
                        and all(x['verified'] and x['restored'] is not None for x in r['faults']))
    save(path/'episode.json',r)
    return r
def main():
    verify()
    assert readj(ROOT/'protocol.lock.json')['sha']==sha('v35/plan.json')
    shell('wm','density','reset')
    assert 'Success' in adb('install','-r',Path('runs/v34/Observer-debug.apk'),timeout=90)
    shell('wm','dismiss-keyguard')
    worker=RecoveryWorker()
    try:
        records=[]
        for j,case in enumerate(plan['cases']):
            for cond in (['clean','fault'] if j%2==0 else ['fault','clean']):
                for method in (['sft','ppo'] if (j+int(cond=='fault'))%2==0 else ['ppo','sft']):
                    d=ROOT/'live'/method/case['id']/cond
                    if '--resume' in sys.argv and (d/'episode.json').exists():
                        r=readj(d/'episode.json')
                        assert r['checkpoint']==sha(ROOT/str(plan['device_seed'])/method/'policy.safetensors')
                    else:r=run_one(worker,method,case,cond)
                    records.append(r)
                    save(ROOT/'live/episodes.json',records)
                    print(len(records),case['id'],cond,method,r['success'],r['recovered'],
                         [e['skill'] for e in r['events']],flush=True)
    finally:
        worker.close();verify();shell('input','keyevent','KEYCODE_HOME')
if __name__=='__main__':main()

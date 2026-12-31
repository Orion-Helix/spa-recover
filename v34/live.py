"""Matched, single-attempt AndroidWorld subset. Run using the project's Python 3.11 venv."""
from world import *
import base64,shutil
from collections import Counter
plan=json.loads(Path('v34/plan.json').read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Worker:
    def __init__(self):
        python=os.environ.get('SPA_MODEL_PYTHON',shutil.which('python'))
        print('worker',python,flush=True)
        self.p=subprocess.Popen([python,'-u','v34/agent.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
        if self.p.stdout.readline().strip()!='READY':raise RuntimeError('worker init failed')
    def call(self,x):
        self.p.stdin.write(json.dumps(x)+'\n');self.p.stdin.flush()
        reply=self.p.stdout.readline().strip()
        if not reply:raise RuntimeError('worker exited')
        return reply
    def predict(self,path,skill):
        return json.loads(self.call(dict(image=base64.b64encode(path.read_bytes()).decode(),skill=skill)))
    def close(self):
        self.p.stdin.close();self.p.wait(timeout=60)
class Miss(Exception):pass

def episode(method,group,spec,worker):
    key,task_name,params,dpi,budget=spec
    folder=OUT/'live'/method/key
    folder.mkdir(parents=True,exist_ok=True)
    env=Env()
    checkpoint=OUT/str(plan['live_seed'])/method/'policy.safetensors'
    assert worker.call(dict(method=method))=='OK'
    result=dict(id=key,group=group,method=method,task=task_name,params=params,dpi=dpi,budget=budget,
                checkpoint=sha(checkpoint),events=[],judges=[],success=False,reason='pending')
    events=result['events']
    verify()
    shell('input','keyevent','KEYCODE_HOME')
    def event(kind,**fields):
        if len(events)>=budget:raise Miss('budget')
        e=dict(step=len(events)+1,kind=kind,**fields)
        events.append(e);return e
    def launch_app(app):
        e=event('open',app=app);start(app);e['activity']=active()
    def picture(name):
        p=folder/(name+'.png')
        snap(p)
        return p
    def press(app,skill):
        guard(app)
        p=picture('step'+str(len(events)+1))
        act=worker.predict(p,skill)
        e=event('tap',skill=skill,app=app,image=p.as_posix(),**act)
        x,y=act['point']
        if not (0<=x<1080 and 66<=y<2274):raise Miss('outside application')
        tap(app,[x,y],.66 if skill in ['save','create','timer','watch'] else .19)
        e['executed']=True
    def enter(value):
        if 'ContactEditorActivity' not in active():raise Miss('editor not open')
        event('type',text=value,app='contacts');type_text('contacts',value)
    def grade(t,label):
        result['judges'].append(score(t,env,folder,label))
        return result['judges'][-1]['score']==1.
    def timer(p,keys):
        t=clk.ClockTimerEntry(p)
        prepare(t,env);launch_app('clock');press('clock','timer')
        for s in keys:press('clock',s)
        return grade(t,'timer')
    try:
        if task_name=='ClockStopWatchRunning':
            t=clk.ClockStopWatchRunning({})
            prepare(t,env);launch_app('clock');press('clock','watch');press('clock','start')
            result['success']=grade(t,'watch')
        elif task_name=='ClockTimerEntry':
            digits=''.join(f"{params[k]:02d}" for k in ['hours','minutes','seconds']).lstrip('0')
            result['success']=timer(params,digits)
        elif task_name in ['ContactsAddContact','ContactToTimer']:
            t=ct.ContactsAddContact(params)
            prepare(t,env);launch_app('contacts')
            press('contacts','create')
            enter(params['name'])
            press('contacts','phone')
            enter(params['number'])
            press('contacts','save')
            time.sleep(.35)
            contact_ok=grade(t,'contact')
            detail=picture('contact')
            if task_name=='ContactsAddContact':
                result['success']=contact_ok
            else:
                if 'QuickContactActivity' not in active():raise Miss('missing contact card')
                answer=worker.predict(detail,'read')
                number=re.sub(r'\D','',answer['raw'])
                e=event('read',app='contacts',image=detail.as_posix(),digits=number,**answer)
                if len(number)!=10 or int(number[-2:])>=60 or int(number[-4:-2])>=60:raise Miss('invalid OCR')
                # The ground truth is supplied only to the evaluator. Only OCR output supplies key presses.
                expected=params['number'][-4:]
                ok=timer(dict(hours=0,minutes=int(expected[:2]),seconds=int(expected[2:])),number[-4:].lstrip('0'))
                result['success']=contact_ok and number==params['number'] and ok
        else:raise ValueError(task_name)
        result['reason']='pass' if result['success'] else 'judge failed'
    except Miss as exc:result['reason']=str(exc)
    result['end']=picture('end').as_posix()
    save(folder/'episode.json',result)
    print(method,key,result['reason'],len(events),[(e['skill'],e['point']) for e in events if e['kind']=='tap'],flush=True)
    return result

def main():
    verify()
    assert 'Success' in adb('install','-r',OUT/'Observer-debug.apk',timeout=90)
    lock=json.loads((OUT/'protocol.lock.json').read_bytes())
    assert lock['sha256']==sha('v34/plan.json')
    info={str(p.relative_to(aw)):sha(p) for p in [aw/'android_world/task_evals/single'/f for f in ('clock.py','contacts.py')]+[aw/'android_world/task_evals/common_validators/contacts_validators.py']}
    save(OUT/'source.json',dict(revision=plan['revision'],files=info,device=d.NAME,serial=d.SERIAL))
    worker=Worker()
    try:
        results=[];current=None
        for group in ['official','cross','stress']:
            for j,spec in enumerate(plan[group]):
                if current!=spec[3]:
                    shell('wm','density',spec[3] if spec[3]!=420 else 'reset')
                    time.sleep(1);current=spec[3]
                for method in (['sft','ppo'] if j%2==0 else ['ppo','sft']):
                    p=OUT/'live'/method/spec[0]/'episode.json'
                    if '--resume' in sys.argv and p.exists():
                        r=json.loads(p.read_bytes())
                        assert r['checkpoint']==sha(OUT/str(plan['live_seed'])/method/'policy.safetensors')
                    else:r=episode(method,group,spec,worker)
                    results.append(r)
                    save(OUT/'live/episodes.json',results)
    finally:
        verify()
        shell('wm','density','reset');shell('input','keyevent','KEYCODE_HOME')
        worker.close()
if __name__=='__main__':main()

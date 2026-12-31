"""Windows ADB bridge for upstream AndroidWorld TaskEval. Never synthesize a task score."""
import sys,types,hashlib
from gui import *
aw=Path('local')/Path('local/aw-path.txt').read_text().strip()
sys.path.insert(0,str(aw.resolve()))
from android_env.proto import adb_pb2
from android_world.task_evals.single import contacts as ct,clock as clk
from android_world.env import representation_utils as ui
from android_world.utils import contacts_utils
CLASSES={c.__name__:c for c in (clk.ClockTimerEntry,clk.ClockStopWatchRunning,ct.ContactsAddContact)}
class Controller:
    def execute_adb_call(self,req):
        res=adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK)
        if req.HasField('get_current_activity'):
            res.get_current_activity.full_activity=active()
        elif req.HasField('generic'):
            args=list(req.generic.args)
            query=['shell','content query --uri content://contacts/phones/ --projection display_name:number']
            if args==query:
                res.generic.output=adb(*args,binary=True)
            elif args==['shell','pm','clear','com.google.android.deskclock']:
                reset('clock');res.generic.output=b'Success'
            elif args==['shell','pm','clear','com.android.providers.contacts']:
                verify()
                assert all(re.fullmatch('20255501[0-9]{2}',c.number) for c in contacts_utils.list_contacts(self))
                assert shell('pm','clear','com.android.providers.contacts')=='Success'
                res.generic.output=b'Success'
            else:raise ValueError(args)
        else:raise ValueError(req)
        return res
class Env:
    def __init__(self):self.controller=Controller()
    def get_state(self):
        # uiautomator dump waits forever on a running stopwatch. Read one live tree.
        current=active()
        assert current.startswith(clock+'/')
        response=shell('am','instrument','-w','lab.spa.awobserver/.Inspect')
        line=next((l for l in response.splitlines() if l.startswith('INSTRUMENTATION_RESULT: rows=')),None)
        if not line:raise RuntimeError(response[:500])
        self.last=json.loads(line.split('=',1)[1])
        if not self.last:raise RuntimeError('Empty accessibility tree')
        return types.SimpleNamespace(ui_elements=[ui.UIElement(text=n['text'],content_description=n['desc'],
              package_name=n['pkg'],resource_id=n['id']) for n in self.last])
def prepare(task,env):
    # The AOSP clock and contact tasks are date-independent. No root, account, or snapshot needed.
    task.initialize_device_time=lambda env:None
    def reset_apps(env):
        for name in task.app_names:shell('am','force-stop',apps[name])
    task._initialize_apps=reset_apps
    task.initialize_task(env)
def score(task,env,folder,tag):
    grade=task.is_successful(env)
    if task.name=='ContactsAddContact':
        data=[dict(name=c.name,number=c.number) for c in contacts_utils.list_contacts(env.controller)]
    else:data=env.last
    save(folder/(tag+'.json'),data)
    return dict(name=task.name,goal=task.goal,params=task.params,score=float(grade),activity=active(),evidence=(folder/(tag+'.json')).as_posix())
if __name__=='__main__':
    verify();env=Env()
    print('visible contacts',contacts_utils.list_contacts(env.controller))
    t=clk.ClockTimerEntry(dict(hours=0,minutes=1,seconds=23))
    prepare(t,env)
    start('clock')
    print('negative',score(t,env,OUT/'smoke','negative'))
    for pt in [[609,222],[208,748],[540,748],[870,748]]:tap('clock',pt,.4)
    print('positive',score(t,env,OUT/'smoke','positive'))
    t2=ct.ContactsAddContact(dict(name='Demo',number='2025550134'))
    prepare(t2,env)
    print('empty',score(t2,env,OUT/'smoke','empty'))
    start('contacts')
    inspect_screen('after_clear')

"""Only temporary selections on a dedicated AndroidWorld AVD. No sharing, deleting or sending."""
import sys
sys.path.insert(0,'v34')
from gui import *
BASE37=Path('runs/v37')
apps['files']='com.android.documentsui'
names=['Arlo','Beau','Cora','Dora','Tara']
files=['SPA37_'+str(i)+'.txt' for i in range(1,6)]
def launch(app):
    shell('am','force-stop',apps[app])
    if app=='contacts':start(app)
    else:
        shell('am','start','-W','-a','android.intent.action.VIEW_DOWNLOADS')
        time.sleep(.45);guard('files')
def longtap(app,x,y):
    guard(app);shell('input','swipe',x,y,x,y,620);time.sleep(.32)
def log(app,key):
    d=BASE37/'probe'
    guard(app);snap(d/(key+'.png'));ns=dump();save(d/(key+'.json'),ns)
    print(key,[(n['id'],n['text'],n['box'],n['desc']) for n in ns if n['text'] or n['click'] or n['desc']],flush=True)
    return ns
def setup():
    verify()
    shell('wm','density','reset');shell('wm','dismiss-keyguard')
    assert set(shell('ls','-1','/sdcard/Download').splitlines())<=set(files)
    for f in files:
        p=BASE37/'probe'/f
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text('SPA Recover demo '+f)
        if f not in shell('ls','-1','/sdcard/Download').splitlines():adb('push',p,'/sdcard/Download/'+f)
    launch('files')
    ns=log('files','downloads')
    if any(n['desc']=='List view' for n in ns):
        tap('files',[950,580]);log('files','list')
    longtap('files',380,756)
    log('files','selected')
    launch('contacts')
    ns=dump()
    current=[n['text'] for n in ns if n['id']=='cliv_name_textview']
    assert 'Tara' in current and set(current)<=set(names)
    for i,s in enumerate(names[:-1]):
        if s in current:continue
        tap('contacts',[963,2110],.7)
        assert 'ContactEditorActivity' in active()
        type_text('contacts',s)
        ns=dump()
        btn=next(n for n in ns if n['text'].lower()=='save')
        x,y,r,b=btn['box']
        tap('contacts',[(x+r)//2,(y+b)//2],.85)
        launch('contacts')
    log('contacts','persons')
    longtap('contacts',415,361)
    log('contacts','chosen')
if __name__=='__main__':setup()

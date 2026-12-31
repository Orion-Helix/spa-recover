"""Instrument only the separate API 33 AVD. View dumps are for demonstration and judging."""
from device34 import *
import re,xml.etree.ElementTree as ET
from PIL import Image
import io
clock='com.android.deskclock'
contacts='com.android.contacts'
apps={'clock':clock,'contacts':contacts}
def shell(*cmd):return adb('shell',*cmd)
def active():
    s=shell('dumpsys','activity','activities')
    m=re.search(r'(?:mResumedActivity|topResumedActivity)[:=].*? u0 ([\w.]+/[\w.]+)',s)
    if not m:raise RuntimeError('No active app')
    return m.group(1)
def guard(app):
    current=active()
    if not current.startswith(apps[app]+'/'):raise RuntimeError(current)
def start(app):
    pkg=apps[app]
    component=shell('cmd','package','resolve-activity','--brief','-a','android.intent.action.MAIN','-c','android.intent.category.LAUNCHER',pkg).splitlines()[-1]
    assert component.startswith(pkg+'/'),component
    shell('am','start','-W','-n',component)
    time.sleep(.5)
    guard(app)
def reset(app):
    verify()
    assert shell('pm','clear',apps[app])=='Success'
def snap(p):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    data=adb('exec-out','screencap','-p',binary=True)
    im=Image.open(io.BytesIO(data))
    assert im.size==(1080,2400)
    p.write_bytes(data)
    return im
def dump():
    for i in range(3):
        res=shell('uiautomator','dump','/data/local/tmp/aw34.xml')
        if 'dumped' in res.lower():break
        time.sleep(.35)
    else:raise RuntimeError(res)
    xml=ET.fromstring(adb('exec-out','cat','/data/local/tmp/aw34.xml',binary=True))
    out=[]
    for el in xml.iter('node'):
        a=el.attrib
        out.append(dict(text=a['text'],desc=a['content-desc'],id=a['resource-id'].split('/')[-1],
                  box=list(map(int,re.findall(r'-?\d+',a['bounds']))),click=a['clickable']=='true',focus=a['focused']=='true',
                  cls=a['class'].split('.')[-1],pkg=a['package']))
    return out
def save(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def inspect_screen(name):
    folder=OUT/'probe'
    snap(folder/(name+'.png'))
    nodes=dump()
    save(folder/(name+'.json'),nodes)
    print(active(),name,flush=True)
    for n in nodes:
        if n['pkg'] in apps.values() and (n['text'] or n['desc'] or n['click'] or n['cls']=='EditText'):
            print(n['id'],n['text'],n['desc'],n['box'],n['focus'],flush=True)
    return nodes
def tap(app,xy,delay=.27):
    guard(app)
    x,y=xy
    assert 0<=x<1080 and 66<=y<2274
    shell('input','tap',x,y)
    time.sleep(delay)
def type_text(app,s):
    guard(app)
    assert re.fullmatch('[a-zA-Z0-9]{1,20}',s)
    shell('input','text',s)
    time.sleep(.28)
if __name__=='__main__':
    verify()
    for app in ['clock','contacts']:
        start(app)
        inspect_screen(app)

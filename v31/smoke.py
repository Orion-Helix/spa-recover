"""Dedicated emulator only. The UI and app-private judge are read separately."""
import io,json,xml.etree.ElementTree as ET
from device import *
from PIL import Image

PKG='lab.spa.recover'
def front():
    line=next((s for s in adb('shell','dumpsys','window','windows').splitlines() if 'mCurrentFocus=' in s),'')
    if not line:
        line=next((s for s in adb('shell','dumpsys','window').splitlines() if 'mCurrentFocus=' in s),'')
    if PKG+'/' not in line:raise RuntimeError('Not the test app: '+line)
def reset(layout):
    verify()
    adb('shell','am','start','-W','-S','-n',PKG+'/.Shop','--ei','layout',layout)
    time.sleep(.55)
    front()
def snapshot():
    return json.loads(adb('shell','run-as',PKG,'cat','files/state.json'))
def screen(path):
    front()
    buf=adb('exec-out','screencap','-p',binary=True)
    im=Image.open(io.BytesIO(buf)).convert('RGB')
    path.write_bytes(buf)
    return im
def controls():
    adb('shell','uiautomator','dump','/data/local/tmp/spa-view.xml')
    root=ET.fromstring(adb('exec-out','cat','/data/local/tmp/spa-view.xml'))
    result={}
    for node in root.iter('node'):
        d=node.attrib
        if d.get('package')==PKG and d.get('class')=='android.widget.Button':
            x,y,r,b=map(int,re.findall(r'\d+',d['bounds']))
            result[d['content-desc']]=dict(box=[x,y,r,b],text=d['text'],selected=d['selected']=='true')
    return result
def tap(box,size):
    x,y,r,b=box
    w,h=size
    assert 0<=x<r<=w and 0<=y<b<=h
    norm=[round(1000*(x+r)/2/(w-1)),round(1000*(y+b)/2/(h-1))]
    coord=[round(val*(lim-1)/1000) for val,lim in zip(norm,size)]
    front()
    adb('shell','input','tap',*coord)
    time.sleep(.45)
    return dict(normalized=norm,pixels=coord)
def run():
    verify()
    print(adb('install','-r',OUT/'SPA-Recover-debug.apk',timeout=80))
    reset(0)
    for i,action in enumerate(['option-350','option-500','add',None]):
        im=screen(OUT/f'step{i}.png')
        nodes=controls()
        state=snapshot()
        print(im.size,nodes,state,flush=True)
        assert (state['selected'], state['cart'])==[(0,0),(350,0),(500,0),(500,500)][i]
        if action:tap(nodes[action]['box'],im.size)
    assert state['sku']=='navy-500' and state['qty']==1
if __name__=='__main__':run()

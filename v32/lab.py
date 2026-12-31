"""Teacher and judge only. They never provide the VLM with boxes or state."""
import sys,json,io,time,hashlib
from pathlib import Path
sys.path.insert(0,'v31')
import smoke
from device import adb,verify,start
from PIL import Image
PKG='lab.spa.vision'
smoke.PKG=PKG
OUT=Path('runs/v32')
DATA=OUT/'demos'

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def ready():
    verify()
    for _ in range(60):
        if adb('shell','getprop','sys.boot_completed')=='1' and 'not found' not in adb('shell','service','check','package'):
            break
        time.sleep(1)
    else:raise TimeoutError('Android package service unavailable')
    if 'Success' not in adb('install','-r',OUT/'SPA-Vision-debug.apk',timeout=90):
        raise RuntimeError('Android install failed')

def begin(layout):
    smoke.reset(layout)
    state=smoke.snapshot()
    if (state['layout'],state['selected'],state['cart'])!=(layout,0,0):
        raise RuntimeError('stale state')

def frame(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    im=smoke.screen(path)
    if im.size!=(720,1280):raise RuntimeError(im.size)
    return im

def inject_pixels(point):
    x,y=point
    if not (0<=x<720 and 56<=y<1178):raise ValueError('outside test app')
    smoke.front()
    adb('shell','input','tap',x,y)
    time.sleep(.4)

def center(box):
    l,t,r,b=box
    return [(l+r)//2,(t+b)//2]

def contains(box,pt):
    l,t,r,b=box
    return l<=pt[0]<r and t<=pt[1]<b

def norm(pt):
    return [round(x*1000/m) for x,m in zip(pt,(719,1279))]

def collect(extra=False):
    ready()
    data=DATA if not extra else OUT/'middle'
    examples=[]
    boxes={}
    for layout in ([40,41,44,45,48,49,52,53,56,57] if extra else range(20)):
        begin(layout)
        shape=layout%4
        if shape not in boxes:
            nodes=smoke.controls()
            boxes[shape]={k:d['box'] for k,d in nodes.items()}
            if set(boxes[shape])!={'option-350','option-500','add'}:raise RuntimeError(nodes)
            save(data/'geometry.json',boxes)
        buttons=boxes[shape]
        for selected in [0,350,500]:
            if selected:
                inject_pixels(center(buttons[f'option-{selected}']))
            path=data/f'{layout:02}-{selected}.png'
            frame(path)
            state=smoke.snapshot()
            if state['selected']!=selected or state['cart']:raise RuntimeError(state)
            left=350 if buttons['option-350'][0]<buttons['option-500'][0] else 500
            for goal in (350,500):
                key='add' if selected==goal else f'option-{goal}'
                x,y=norm(center(buttons[key]))
                target=dict(left=left,selected=selected,x=x,y=y)
                examples.append(dict(layout=layout,image=path.as_posix(),goal=goal,box=buttons[key],
                    target=target,split='train' if (layout%40)<16 else 'valid'))
        print('captured',layout,buttons,len(examples),flush=True)
        save(data/'samples.json',examples)
    assert len(examples)==(60 if extra else 120)

if __name__=='__main__':collect('--middle' in sys.argv)

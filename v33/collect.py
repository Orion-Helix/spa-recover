"""Record every non-terminal screen and control geometry. No geometry goes to the policy."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'v32')
from lab import smoke,begin,frame,center,inject_pixels,save
from device import start,adb,verify
OUT=Path('runs/v33')
PKG='lab.spa.layout'
config=Path('v33/protocol.json')
plan=json.loads(config.read_bytes())

def install():
    start()
    verify()
    smoke.PKG=PKG
    if 'Success' not in adb('install','-r',OUT/'SPA-Layout-debug.apk',timeout=90):
        raise RuntimeError('APK install failed')

def main():
    install()
    save(OUT/'protocol.lock.json',dict(plan=plan,sha256=hashlib.sha256(config.read_bytes()).hexdigest()))
    for part,ids in [('train',[i for i in plan['train'] if type(i)==int]),('test',plan['new_test'])]:
        rows=[]
        for i in ids:
            begin(i)
            boxes={k:v['box'] for k,v in smoke.controls().items()}
            assert set(boxes)=={'option-350','option-500','add'}
            assert all(b[1]>=56 and b[3]<1178 for b in boxes.values())
            screens={}
            for sel in (0,350,500):
                if sel:inject_pixels(center(boxes['option-'+str(sel)]))
                path=OUT/'frames'/f'{i}-{sel}.png'
                frame(path)
                assert smoke.snapshot()['selected']==sel
                screens[str(sel)]=path.as_posix()
            rows.append(dict(layout=i,boxes=boxes,images=screens))
            print(part,i,boxes,flush=True)
            save(OUT/(part+'.json'),rows)
if __name__=='__main__':main()

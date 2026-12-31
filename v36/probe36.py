"""Capture the evaluator's geometry. Never supplied to the Qwen worker."""
import sys
sys.path.insert(0,'v34')
from gui import *
root=Path('runs/v36/layout')
def resize(h):
    verify()
    shell('wm','size','reset' if h==2400 else '1080x'+str(h))
    time.sleep(.55)
def capture(p,h):
    data=adb('exec-out','screencap','-p',binary=True)
    im=Image.open(io.BytesIO(data))
    assert im.size==(1080,h),im.size
    p.write_bytes(data)
    return im
def main():
    verify()
    shell('wm','density','reset')
    try:
        for h in (2400,2160,1920,2688,1800):
            resize(h)
            reset('clock');start('clock')
            folder=root/str(h);folder.mkdir(parents=True,exist_ok=True)
            capture(folder/'home.png',h)
            tap('clock',[609,222],.45)
            nodes=dump()
            boxes={n['id'].split('_')[-1]:n['box'] for n in nodes if n['id'].startswith('timer_setup_digit_')}
            boxes.update({k:next(n['box'] for n in nodes if n['desc']==d) for k,d in [('menu','More options'),('watch','Stopwatch')]})
            boxes['erase']=next(n['box'] for n in nodes if n['id']=='timer_setup_delete')
            save(folder/'boxes.json',boxes);save(folder/'nodes.json',nodes)
            capture(folder/'blank.png',h)
            print(h,boxes['1'],boxes['0'],boxes['erase'],flush=True)
            tap('clock',[1020,184])
            capture(folder/'menu.png',h)
            if h==2400:print([(n['text'],n['box']) for n in dump() if n['text']])
            shell('input','keyevent','BACK')
    finally:resize(2400)
if __name__=='__main__':main()

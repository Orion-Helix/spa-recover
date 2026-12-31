"""Real Android matched trials and a separate targeted forgetting regression."""
from spec38 import *
from live37 import (verify,adb,shell,launch,layout,dump,run,Encoder,Planner,Judge)
import argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    opt=parser.parse_args()
    key=locked()
    trained=read(ROOT/'fit'/'lock.json')
    assert trained['plan']==key and len(trained['models'])==24
    assert all(digest(p)==h for p,h in trained['models'].items())
    verify()
    assert 'Success' in adb('install','-r',PRIOR/'Count-debug.apk',timeout=90)
    shell('wm','dismiss-keyguard')
    enc=Encoder();model=Planner(enc);seen=set()
    judges={a:Judge(a) for a in APPS}
    try:
        for i,(app,c,seed,method) in enumerate(jobs(),1):
            d=dest(app,c,seed,method)
            p=d/'episode.json'
            frozen=checkpoint(seed,method,'both')
            if p.exists():
                if not opt.resume:raise FileExistsError('Archive the previous run or use --resume')
                r=read(p)
                assert r['plan']==key and r['checkpoint']==digest(frozen)
                continue
            verify()
            if app not in seen:
                launch(app);ns=dump()
                if app=='files' and any(n['desc']=='List view' for n in ns):
                    from device37 import tap
                    tap(app,[950,580]);ns=dump()
                assert layout(app,ns)==read(PRIOR/'bank'/app/'layout.json')
                seen.add(app)
            r=run(model,app,app,'both',c,seed,method,d,judges[app],key,model_path=frozen)
            save(p,r)
            print(i,app,c['id'],seed,method,r['reason'],[x['action'] for x in r['events']],flush=True)
    finally:
        verify();shell('input','keyevent','KEYCODE_HOME')
if __name__=='__main__':main()

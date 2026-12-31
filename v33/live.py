"""Run the predeclared matched Android subset with isolated screenshot-only workers."""
import sys,subprocess
from collect import install,smoke,begin
from scenes import *
from play import Policy,episode
class SpatialWorker(Policy):
    def __init__(self,path):
        self.p=subprocess.Popen([sys.executable,'-u','v33/worker.py',str(path)],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,encoding='utf8',text=True)
        if self.p.stdout.readline().strip()!='READY':raise RuntimeError('worker failed')
def run(method):
    if method not in ('sft','ppo'):raise ValueError(method)
    d=ROOT/str(plan['live_seed'])/method
    path=d/'policy.safetensors'
    assert path.is_file()
    worker=SpatialWorker(path)
    rows=[]
    try:
        for i in plan['live']:
            begin(i)
            boxes={k:v['box'] for k,v in smoke.controls().items()}
            assert boxes==next(r['boxes'] for r in read(ROOT/'test.json') if r['layout']==i)
            for goal in goals:
                for fault in [False,True]:
                    if goal!=350 or fault:begin(i)
                    r=episode(worker,d/'live',i,goal,fault,boxes)
                    rows.append(r)
                    print(method,i,goal,fault,r['success'],[e['requested'] for e in r['events']],flush=True)
                    write(d/'live/episodes.json',rows)
    finally:worker.close()
    write(d/'live/metrics.json',dict(checkpoint=digest(path),episodes=len(rows),normal=sum(r['success'] for r in rows[::2]),
        disturbed=sum(r['success'] for r in rows[1::2]),triggered=sum(r['fired_at'] is not None for r in rows),
        recovered=sum(r['recovered'] is True for r in rows),
        paired=sum(a['success'] and b['success'] for a,b in zip(rows[::2],rows[1::2]))))
if __name__=='__main__':
    install()
    for method in (sys.argv[1:] or ['sft','ppo']):run(method)

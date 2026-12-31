"""Vision-only closed-loop Android evaluation. Run from SPA-Recover root."""
import argparse,sys,time,subprocess,json,io,base64
from pathlib import Path
from lab import OUT,smoke,center,contains,inject_pixels,save,begin,ready,frame
from vision import parse

class Policy:
    """The worker receives only task capacity and PNG data. No state or execution metadata."""
    def __init__(self,model):
        self.p=subprocess.Popen([sys.executable,'-u','v32/worker.py',model],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,encoding='utf8',text=True)
        if self.p.stdout.readline().strip()!='READY':raise RuntimeError('model failed to start')
    def step(self,ml,screen):
        data=dict(ml=ml,png=base64.b64encode(screen.read_bytes()).decode())
        self.p.stdin.write(json.dumps(data)+'\n')
        self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line:raise RuntimeError('policy exited')
        return json.loads(line)
    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=90)

def judge(state,layout,goal,legacy=False):
    sku=f'navy-{goal}' if legacy else str(layout//4)+'-'+str(goal)
    return (state['layout']==layout and state['qty']==1 and state['cart']==goal and
            state['sku']==sku and state['price_cents']==6900)

def episode(policy,root,layout,goal,fault,buttons,legacy=False):
    folder=root/f'{layout}-{goal}-{int(fault)}'
    if not buttons:
        buttons.update({k:v['box'] for k,v in smoke.controls().items()})
        if set(buttons)!={'option-350','option-500','add'}:raise RuntimeError(buttons)
    events=[]
    fired_at=None
    fixed_at=None
    reason='budget'
    state=smoke.snapshot()
    for t in range(4):
        path=folder/f'{t}.png'
        frame(path)
        # All three variables below are produced before the injector consults any geometry.
        prediction=policy.step(goal,path)
        xy=parse(prediction['raw'])
        ev=dict(t=t,image=path.as_posix(),**prediction,requested=xy,executed=None)
        events.append(ev)
        if xy is None or not 56<=xy[1]<1178:
            reason='invalid'
            break
        effect=xy
        if fault and fired_at is None and contains(buttons[f'option-{goal}'],xy):
            effect=center(buttons[f'option-{850-goal}'])
            fired_at=t
        inject_pixels(effect)
        state=smoke.snapshot()
        ev.update(executed=effect,after=state)
        if fired_at is not None and fired_at<t and fixed_at is None and state['selected']==goal:
            fixed_at=t
        if state['qty']>0:
            reason='submitted'
            break
    frame(folder/'end.png')
    win=judge(state,layout,goal,legacy)
    return dict(layout=layout,goal=goal,fault=fault,buttons=buttons,events=events,
                stop=reason,state=state,success=win,fired_at=fired_at,fixed_at=fixed_at,
                recovered=(win and fixed_at is not None and fixed_at-fired_at<=3) if fired_at is not None else None)

def run():
    arg=argparse.ArgumentParser()
    arg.add_argument('--model')
    arg.add_argument('--split',choices=['dev','test','legacy'],default='test')
    variants=arg.add_mutually_exclusive_group()
    variants.add_argument('--middle',action='store_true')
    variants.add_argument('--calibrated',action='store_true')
    args=arg.parse_args()
    from device import start,adb
    start()
    legacy=args.split=='legacy'
    if legacy:
        smoke.PKG='lab.spa.recover'
        if 'Success' not in adb('install','-r','runs/v31/SPA-Recover-debug.apk',timeout=90):
            raise RuntimeError('Legacy APK failed to install')
    else:ready()
    block=4 if args.split=='dev' else 5
    destination=OUT/'calibrated' if args.calibrated else OUT/'extended' if args.middle else OUT
    if not args.model:args.model=str(destination/'adapter')
    root=destination/(args.split+('-base' if args.model=='base' else ''))
    results=[]
    policy=Policy(args.model)
    try:
        for layout in (range(2) if legacy else range(4*block,4*block+4)):
            buttons={}
            for goal in (500,350):
                for fault in (False,True):
                    begin(layout)
                    row=episode(policy,root,layout,goal,fault,buttons,legacy)
                    results.append(row)
                    print(layout,goal,fault,row['stop'],row['success'],[e['requested'] for e in row['events']],flush=True)
                    save(root/'episodes.json',results)
    finally:policy.close()
    normal=[r for r in results if not r['fault']]
    disturbed=[r for r in results if r['fault']]
    metrics=dict(model=args.model,group='legacy' if legacy else block,N=len(normal),
                 normal=sum(r['success'] for r in normal),
                 injected=sum(r['success'] for r in disturbed),
                 triggered=sum(r['fired_at'] is not None for r in disturbed),
                 recovered=sum(r['recovered'] is True for r in disturbed),
                 paired=sum(a['success'] and b['success'] for a,b in zip(normal,disturbed)),
                 invalid=sum(r['stop']=='invalid' for r in results))
    save(root/'metrics.json',metrics)
    print(metrics)
if __name__=='__main__':run()

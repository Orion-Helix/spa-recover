"""Joint categorical recovery action and visual tap policy. Forward accepts pixels and a target only."""
from observe import *
import sys,base64,io,time,contextlib
sys.path.insert(0,'v34')
from agent import Mobile,Encoder,skills,xy,tensor,torch,nn,F,Frames,transcribe,load
ACTIONS=['append','erase','timer','finish']
def option(action,visible,goal):
    return candidate(visible,goal) if action==0 else ACTIONS[action]
class Recovery(Mobile):
    def __init__(self,enc):
        super().__init__(enc)
        self.restore('runs/v34/34/warm/policy.safetensors')
        old=self.maps
        self.maps=nn.Conv2d(48,17,1).cuda()
        with torch.no_grad():
            self.maps.weight[:16].copy_(old.weight);self.maps.bias[:16].copy_(old.bias)
        self.critic.requires_grad_(False)
        self.recovery=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,4)).cuda()
        self.value=nn.Sequential(nn.Linear(6,32),nn.Tanh(),nn.Linear(32,1)).cuda()
        self.eval()
    def forward(self,h,feat,candidates):
        _,_,maps=super().forward(h,candidates)
        taps=torch.stack([maps[torch.arange(len(h)),candidates],maps[:,16],maps[:,0]],dim=1)
        return self.recovery(feat).log_softmax(-1),taps,self.value(feat).flatten()
def make_batch(hidden,status,goals):
    return (torch.stack(hidden),torch.tensor([features(s,g) for s,g in zip(status,goals)],device='cuda'),
       torch.tensor([skills.index(candidate(s,g)) for s,g in zip(status,goals)],device='cuda'))
@torch.no_grad()
def main(out):
    enc=Encoder()
    model=Recovery(enc)
    base=Mobile(enc)
    # Both modules share the encoder tail. Reload the evaluation weights after each role change.
    reader=Reader();ocr=load('base');frames=Frames()
    role=None
    print('READY',file=out,flush=True)
    for line in sys.stdin:
        q=json.loads(line)
        assert set(q)=={'image','target','method'}
        im=Image.open(io.BytesIO(base64.b64decode(q['image']))).convert('RGB')
        t=time.perf_counter();goal=q['target'];method=q['method']
        assert method in ('sft','ppo')
        if goal=='read':
            result=dict(raw=transcribe(ocr,frames,im))
        elif goal in ('create','phone','save'):
            if role!='contact':
                base.restore('runs/v34/34/sft/policy.safetensors');role='contact'
            lp=base(tensor(enc,im)[None],torch.tensor([skills.index(goal)],device='cuda'))[0][0]
            result=dict(index=lp.argmax().item(),point=xy(lp.argmax().item()),skill=goal)
        else:
            if role!=method:
                model.restore(ROOT/str(plan['device_seed'])/method/'policy.safetensors');role=method
            status=reader.read(im)
            assert goal.isdigit() and 1<=len(goal)<=6
            act,loc,v=model(*make_batch([tensor(enc,im)],[status],[goal]))
            a=act[0].argmax().item()
            index=loc[0,a].argmax().item() if a!=3 else None
            result=dict(visible=status,skill=option(a,status,goal),action=ACTIONS[a],
                 action_probs=act.exp().flatten().tolist(),index=index,point=xy(index) if a!=3 else None)
        print(json.dumps(dict(**result,seconds=time.perf_counter()-t)),file=out,flush=True)
if __name__=='__main__':
    stdout=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):main(stdout)

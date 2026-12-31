"""Models receive only screenshot, target and checkpoint selection."""
from screen36 import *
from policy35 import Encoder,Mobile,Recovery,Frames,load,torch,contextlib,transcribe,tensor,skills,xy,make_batch,option,ACTIONS,base64,io,json
@torch.no_grad()
def run(out):
    enc=Encoder();model=Recovery(enc);contact=Mobile(enc)
    role=None;ocr=None
    print('READY',file=out,flush=True)
    for line in sys.stdin:
        q=json.loads(line)
        assert set(q)=={'image','target','method','seed'}
        im=Image.open(io.BytesIO(base64.b64decode(q['image']))).convert('RGB')
        goal=q['target'];key=q['seed'],q['method']
        assert key[0] in SEEDS and key[1] in METHODS
        if goal=='read':
            if ocr is None:ocr=load('base');frames=Frames()
            res=dict(raw=transcribe(ocr,frames,im))
        elif goal in ('create','phone','save'):
            if role!='contacts':
                contact.restore('runs/v34/34/sft/policy.safetensors');role='contacts'
            lp=contact(tensor(enc,im)[None],torch.tensor([skills.index(goal)],device='cuda'))[0][0]
            i=lp.argmax().item()
            res=dict(index=i,point=xy(i),skill=goal)
        else:
            assert goal.isdigit()
            if role!=key:
                model.restore(checkpoint(*key));role=key
            obs=state(im)
            if obs in ('MENU','UNKNOWN'):
                res=dict(visible=obs,skill='back' if obs=='MENU' else 'unreadable',point=None)
            else:
                x=tensor(enc,im.resize((1080,2400),Image.Resampling.LANCZOS))
                act,loc,_=model(*make_batch([x],[obs],[goal]))
                a=act[0].argmax().item()
                i=loc[0,a].argmax().item() if a!=3 else None
                res=dict(visible=obs,skill=option(a,obs,goal),action=ACTIONS[a],index=i,
                      probs=act.exp().flatten().tolist(),point=point(i,im.height) if i!=None else None)
        print(json.dumps(res),file=out,flush=True)
if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):run(out)

"""Qwen vision LoRA spatial action distribution. No app identifiers or geometry in the worker."""
import sys,json,base64,contextlib,time
from pathlib import Path
sys.path.insert(0,'v33')
from policy import Encoder,Actor,N,H,W,torch,nn,F,Image,io,read,write,load
from vision import Frames
outdir=Path('runs/v34')
plan34=read('v34/plan.json')
skills=['timer','watch','start','create','phone','save']+list('0123456789')
def xy(idx):
    i,j=divmod(int(idx),W)
    return [round((j+.5)*1080/W),round((i+.5)*2400/H)]
class Mobile(Actor):
    def __init__(self,enc):
        super().__init__(enc)
        # Transfer the shared visual/spatial weights, replacing the 3-channel task head.
        self.restore(Path('runs/v33/33/warm/policy.safetensors'))
        self.maps=nn.Conv2d(48,len(skills),1).cuda()
        del self.gate
        self.critic=nn.Sequential(nn.Linear(144+len(skills),64),nn.Tanh(),nn.Linear(64,1)).cuda()
        self.eval()
    def forward(self,hidden,goal):
        b=len(hidden)
        cu=torch.arange(b+1,device='cuda',dtype=torch.int32)*N
        h=self.tail(hidden.flatten(0,1),cu_seqlens=cu,position_embeddings=tuple(u.repeat(b,1) for u in self.enc.pos))
        h=h.reshape(b,N//4,4,-1)[:,self.enc.inv].reshape(b,H//2,W//2,2,2,-1)
        h=h.permute(0,1,3,2,4,5).reshape(b,N,-1)
        f=self.embed(h.float())
        z=self.spatial(f.transpose(1,2).reshape(b,-1,H,W))
        lp=self.maps(z).flatten(2).log_softmax(-1)
        logp=lp[torch.arange(b,device='cuda'),goal]
        pooled=(logp.exp().unsqueeze(1)@torch.cat([f,z.flatten(2).transpose(1,2)],-1)).squeeze(1)
        value=self.critic(torch.cat([pooled.detach(),F.one_hot(goal,len(skills)).float()],-1)).flatten()
        return logp,value,lp
def tensor(enc,im):
    assert im.size==(1080,2400)
    return enc.encode(im.convert('RGB').resize((720,1280),Image.Resampling.LANCZOS))
@torch.no_grad()
def transcribe(model,frames,im):
    im=im.convert('RGB').resize((560,1232),Image.Resampling.LANCZOS)
    v=frames.image(images=im,return_tensors='pt')
    tok=frames.tok
    prompt=tok.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',
       text='Read the mobile phone number displayed in the contact screenshot. Return only the complete ten digits without spaces or punctuation.')])],tokenize=False,add_generation_prompt=True)
    ids=tok.encode(prompt.replace('<|image_pad|>','<|image_pad|>'*(int(v.image_grid_thw.prod())//4)),add_special_tokens=False)
    x=torch.tensor([ids],device='cuda')
    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),pixel_values=v.pixel_values.bfloat16().cuda(),
        image_grid_thw=v.image_grid_thw.cuda(),max_new_tokens=20,do_sample=False,temperature=1.,top_p=1.,top_k=50)
    return tok.decode(y[0,len(ids):],skip_special_tokens=True).strip()
@torch.no_grad()
def worker(stdout):
    enc=Encoder()
    m=Mobile(enc)
    reader=load('base')
    frames=Frames()
    print('READY',file=stdout,flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if set(request)=={'method'}:
            method=request['method']
            assert method in ['sft','ppo']
            m.restore(outdir/str(plan34['live_seed'])/method/'policy.safetensors')
            print('OK',file=stdout,flush=True);continue
        assert set(request)=={'image','skill'}
        im=Image.open(io.BytesIO(base64.b64decode(request['image'])))
        start=time.perf_counter()
        s=request['skill']
        if s=='read':
            res=dict(raw=transcribe(reader,frames,im))
        else:
            lp=m(tensor(enc,im)[None],torch.tensor([skills.index(s)],device='cuda'))[0][0]
            index=lp.argmax().item()
            res=dict(index=index,point=xy(index),prob=lp[index].exp().item())
        print(json.dumps(dict(**res,seconds=time.perf_counter()-start)),file=stdout,flush=True)
if __name__=='__main__':
    stdout=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):worker(stdout)

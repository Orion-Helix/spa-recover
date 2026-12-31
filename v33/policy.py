"""Train Qwen's final ViT attention LoRA and a spatial click distribution."""
import sys,math,io,copy
sys.path.insert(0,'v32')
from vision import load,torch,Image,Qwen2VLImageProcessor,BASE,SIZE
from scenes import *
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
H,W=42,24
N=H*W
def pixel(index):
    i,j=divmod(int(index),W)
    return [round((j+.5)*720/W),round((i+.5)*1280/H)]

class Encoder:
    """Cache the frozen prefix only. The final block is always recomputed with gradients in updates."""
    def __init__(self):
        m=load(PREV/'extended/adapter')
        self.v=m.base_model.model.model.visual
        self.v.requires_grad_(False).eval()
        self.proc=Qwen2VLImageProcessor.from_pretrained(BASE,local_files_only=True)
        self.grid=torch.tensor([[1,H,W]])
        self.inv=self.v.get_window_index(self.grid)[0].argsort().cuda()
        self.cache={}
        self.pos=None
        assert 31 in self.v.fullatt_block_indexes
        self.tail=self.v.blocks[31]
        for n,p in self.tail.named_parameters():
            if 'lora_' in n:p.requires_grad_(True)
        assert sum(p.numel() for p in self.tail.parameters() if p.requires_grad)==61440
        self.initial={n:p.detach().clone() for n,p in self.tail.named_parameters() if p.requires_grad}
    @torch.no_grad()
    def encode(self,im):
        if im.size!=(720,1280):raise ValueError(im.size)
        inputs=self.proc(images=im.convert('RGB').resize(SIZE,Image.Resampling.LANCZOS),return_tensors='pt')
        assert inputs.image_grid_thw.equal(self.grid)
        out=[]
        def hook(m,a,kw):
            out.append(a[0].detach())
            self.pos=kw['position_embeddings']
        handle=self.tail.register_forward_pre_hook(hook,with_kwargs=True)
        try:self.v(inputs.pixel_values.cuda().bfloat16(),grid_thw=self.grid.cuda())
        finally:handle.remove()
        return out[0]
    def preload(self,rows):
        for r in rows:
            for path in r['images'].values():
                if path not in self.cache:
                    with Image.open(path) as im:self.cache[path]=self.encode(im)
    def batch(self,items):
        return (torch.stack([self.cache[r['images'][str(s)]] for r,s,g in items]),
                torch.tensor([int(g==500) for r,s,g in items],device='cuda'))
    def reset(self):
        with torch.no_grad():
            for n,p in self.tail.named_parameters():
                if n in self.initial:p.copy_(self.initial[n])

class Actor(nn.Module):
    def __init__(self,enc):
        super().__init__()
        self.tail=enc.tail
        self.enc=enc
        self.embed=nn.Sequential(nn.LayerNorm(1280),nn.Linear(1280,96),nn.GELU())
        self.spatial=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
                                   nn.Conv2d(64,48,3,padding=1),nn.GELU())
        self.maps=nn.Conv2d(48,3,1)
        self.gate=nn.Sequential(nn.Linear(96+48,64),nn.GELU(),nn.Linear(64,1))
        self.critic=nn.Sequential(nn.Linear(144*2,64),nn.Tanh(),nn.Linear(64,1))
        self.cuda().eval() # no LoRA dropout when comparing new and old probabilities
    def forward(self,hidden,goal):
        b=hidden.shape[0]
        cu=torch.arange(b+1,device='cuda',dtype=torch.int32)*N
        pos=tuple(u.repeat(b,1) for u in self.enc.pos)
        h=self.tail(hidden.flatten(0,1),cu_seqlens=cu,position_embeddings=pos)
        # undo window ordering, then undo 2x2 spatial merging order
        h=h.reshape(b,N//4,4,-1)[:,self.enc.inv].reshape(b,H//2,W//2,2,2,-1)
        h=h.permute(0,1,3,2,4,5).reshape(b,N,-1)
        f=self.embed(h.float())
        z=self.spatial(f.transpose(1,2).reshape(b,-1,H,W))
        raw=self.maps(z).flatten(2)
        # Three learned heatmaps. No candidate locations or boxes supplied to the network.
        logmaps=F.log_softmax(raw,-1)
        reps=logmaps.exp().detach() @ torch.cat([f,z.flatten(2).transpose(1,2)],-1)
        which=torch.arange(b,device=goal.device)
        selected=reps[which,goal]
        gate=self.gate(selected).squeeze(-1)
        value=self.critic(torch.cat([selected,reps[:,2]],-1).detach()).squeeze(-1)
        # Marginalize the latent action type before sampling, so PPO uses the actual tap probability.
        lp=torch.logaddexp(logmaps[which,goal]+F.logsigmoid(-gate[:,None]),logmaps[:,2]+F.logsigmoid(gate[:,None]))
        return lp,value,logmaps,gate
    def params(self):return {k:v for k,v in self.named_parameters() if v.requires_grad}
    def dump(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        save_file({k:p.detach().cpu().contiguous() for k,p in self.params().items()},str(path))
    def restore(self,path):
        sd=load_file(str(path))
        assert set(sd)==set(self.params())
        with torch.no_grad():
            for k,p in self.params().items():p.copy_(sd[k])
    @torch.no_grad()
    def evaluate(self,rows):
        items=prompts(rows);points=[]
        for i in range(0,len(items),12):
            lp=self(*self.enc.batch(items[i:i+12]))[0]
            points.extend(pixel(idx) for idx in lp.argmax(-1).tolist())
        return evaluate(rows,points)
    @torch.no_grad()
    def predict(self,im,ml):
        h=self.enc.encode(im)
        lp=self(h[None],torch.tensor([int(ml==500)],device='cuda'))[0][0]
        return pixel(lp.argmax().item()),lp.max().exp().item()

if __name__=='__main__':
    enc=Encoder()
    g=groups()
    enc.preload(g['train'][:2])
    actor=Actor(enc)
    x=enc.batch(prompts(g['train'][:2])[:4])
    lp,v,_,_=actor(*x)
    print(lp.shape,lp.exp().sum(-1),v)
    (-lp[:,480].mean()).backward()
    print('grad',[(n,p.grad.norm().item()) for n,p in actor.params().items() if n.startswith('tail')])

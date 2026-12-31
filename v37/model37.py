"""Shared paired-image encoder. All five proposals plus STOP compete in one unmasked distribution."""
from protocol import *
import sys
sys.path.insert(0,'v33')
from policy import Encoder,Actor,H,W,N,torch,nn,F,Image
from fit import update,revision
import numpy as np
def observe(enc,im,proposals):
    im=im.convert('RGB')
    assert im.size==(1080,2400) and len(proposals)==5
    h=enc.encode(im.resize((720,1280),Image.Resampling.LANCZOS))
    # Generic region pooling over ViT patches. No accessibility labels or checked status.
    y=(np.arange(H)+.5)*im.height/H
    masks=[];thumbs=[]
    for box in proposals:
        l,t,r,b=box
        overlap=np.maximum(0,np.minimum(y+1200/H,b)-np.maximum(y-1200/H,t))
        masks.append(overlap/overlap.sum())
        thumbs.append(np.asarray(im.crop(box).resize((96,12),Image.Resampling.BOX)))
    return h,torch.tensor(np.array(masks),device='cuda',dtype=torch.float32),torch.tensor(np.stack(thumbs),device='cuda')/255.
def join(items):return tuple(torch.stack(t) for t in zip(*items))
class Planner(Actor):
    def __init__(self,enc):
        nn.Module.__init__(self)
        self.enc=enc;self.tail=enc.tail
        self.norm=nn.LayerNorm(1280)
        self.embed=nn.Sequential(nn.Linear(1280,48),nn.GELU(),nn.Linear(48,16))
        self.row=nn.Sequential(nn.Linear(16*3+9,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.tap=nn.Sequential(nn.Linear(144,48),nn.SiLU(),nn.Linear(48,1))
        self.stop=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.critic=nn.Sequential(nn.Linear(96,48),nn.Tanh(),nn.Linear(48,1))
        self.cuda().eval()
    def visual(self,x):
        h,pool,rgb=x
        b=len(h);cu=torch.arange(b+1,device='cuda',dtype=torch.int32)*N
        z=self.tail(h.flatten(0,1),cu_seqlens=cu,position_embeddings=tuple(u.repeat(b,1) for u in self.enc.pos))
        z=z.reshape(b,N//4,4,-1)[:,self.enc.inv].reshape(b,H//2,W//2,2,2,-1)
        z=z.permute(0,1,3,2,4,5).reshape(b,H,W,-1).float()
        tokens=self.norm(pool@z.mean(2))
        return self.embed(tokens),rgb
    def decide(self,features,i,j):
        z,pixels=features
        left,right=z[i],z[j]
        diff=pixels[j]-pixels[i]
        x=torch.cat([left,right,(left-right).abs(),diff.mean((2,3))*10,
                     diff.abs().mean((2,3))*10,diff.abs().amax((2,3))],-1)
        f=self.row(x)
        summary=torch.cat([f.mean(1),f.amax(1)],-1)
        logits=self.tap(torch.cat([f,summary[:,None].expand(-1,5,-1)],-1)).squeeze(-1)
        return torch.cat([logits,self.stop(summary)],-1).log_softmax(-1),self.critic(summary.detach()).flatten()
    def forward(self,bank,pairs):
        unique=list(dict.fromkeys(x for pair in pairs for x in pair))
        lookup={k:i for i,k in enumerate(unique)}
        chunks=[self.visual(join([bank[k] for k in unique[t:t+12]])) for t in range(0,len(unique),12)]
        f=tuple(torch.cat(g) for g in zip(*chunks))
        return self.decide(f,[lookup[x] for x,y in pairs],[lookup[y] for x,y in pairs])
@torch.no_grad()
def bank37(enc,app,states):
    b={}
    for s in states:
        with Image.open(screen(app,s)) as im:b[s]=observe(enc,im,boxes(app))
    return b

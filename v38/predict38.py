"""One screenshot pair to a ranked click/stop distribution. Never connects to ADB."""
from spec38 import *
from model37 import Encoder,Planner,torch,Image,observe
from protocol import boxes,centers
import argparse,json

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app',choices=APPS,default='files',help='Select calibrated row geometry')
    parser.add_argument('--current',type=Path)
    parser.add_argument('--goal',type=Path)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=38)
    parser.add_argument('--method',choices=['before',*MODES],default='sft')
    parser.add_argument('--arm',choices=ARMS,default='both')
    opt=parser.parse_args()
    if bool(opt.current)!=bool(opt.goal):parser.error('Provide both --current and --goal')
    path=checkpoint(opt.seed,opt.method,opt.arm)
    if opt.method!='before':
        assert digest(path)==read(ROOT/'fit'/'lock.json')['models'][path.as_posix()]
    enc=Encoder();model=Planner(enc);model.restore(path)
    proposals=boxes(opt.app);inputs=[]
    for p in [opt.current or screen(opt.app,7),opt.goal or screen(opt.app,25)]:
        with Image.open(p) as im:
            if im.size!=(1080,2400):raise ValueError('Expected a 1080 x 2400 test screenshot')
            inputs.append(observe(enc,im,proposals))
    lp,_=model(inputs,[(0,1)])
    a=lp[0].argmax().item()
    print(json.dumps(dict(action='stop' if a==5 else 'tap',row=None if a==5 else a+1,
        point=None if a==5 else centers(opt.app)[a],probabilities=lp[0].exp().tolist(),model=path.as_posix())))
if __name__=='__main__':main()

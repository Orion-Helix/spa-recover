"""Re-evaluate V3.2's autoregressive LoRA checkpoint on a matched screenshot bank."""
from scenes import *
import sys
sys.path.insert(0,'v32')
from vision import *
from train import decode_check
def main():
    g=groups(True)
    model=load(PREV/'extended/adapter')
    frames=Frames()
    for key in ('new','known','legacy'):
        rows=[]
        for r,s,goal in prompts(g[key]):
            box=r['boxes'][target(s,goal)]
            left=min(goals,key=lambda ml:r['boxes']['option-'+str(ml)][0])
            x,y=[round((box[k]+box[k+2])*500/[719,1279][k]) for k in (0,1)]
            rows.append(dict(image=r['images'][str(s)],goal=goal,box=box,target=dict(left=left,selected=s,x=x,y=y)))
        pred=decode_check(model,frames,rows,[frames.encode(Image.open(row['image']),row['goal']) for row in rows])
        res=evaluate(g[key],[p['pixels'] for p in pred])
        res['original']=pred
        write(ROOT/'baseline'/f'{key}.json',res)
        print(key,res['metrics'],flush=True)
if __name__=='__main__':main()

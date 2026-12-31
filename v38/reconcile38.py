"""Separate numerical batching effects from changing observations on the 11 historical regressions."""
from spec38 import *
from fit37 import Encoder,Planner,torch,bank37,table
from model37 import observe,Image
from protocol import boxes
import numpy as np
@torch.no_grad()
def main():
    enc=Encoder();model=Planner(enc);model.restore(initial(38))
    b=bank37(enc,'files',STATES);g=25
    pairs=[(s,c['goal']) for s in STATES for c in CASES]
    pred,_=table(model,b,pairs)
    def predict(x):
        return model([x,b[g]],[(0,1)])[0][0].exp()
    output=[]
    for c in lost():
        folder=dest('files',c,38,'before')
        r=read(folder/'episode.json');s=c['start']
        diffs=[]
        for step,e in enumerate(r['events']):
            with Image.open(e['image']) as a,Image.open(screen('files',s)) as ref:
                x=observe(enc,a,boxes('files'))
                changed=np.any(np.asarray(a.convert('RGB'))!=np.asarray(ref.convert('RGB')),axis=2)
            live=predict(x)
            batch=pred[pairs.index((s,g))].exp()
            single=predict(b[s])
            assert int(live.argmax())==e['action']
            diffs.append(dict(step=step,state=s,archived_batch=int(batch.argmax()),
                              archived_one=int(single.argmax()),live=int(live.argmax()),
                              changed_pixels=int(changed.sum()),list_pixels=int(changed[664:1624].sum()),
                              batched_p=batch.tolist(),single_p=single.tolist(),live_p=live.tolist()))
            if e['action']!=5:s^=1<<e['action']
        output.append(dict(case=c['id'],passed=r['success'],steps=diffs))
        print(c['id'],r['success'],[(e['archived_batch'],e['archived_one'],e['live'],e['list_pixels']) for e in diffs])
    save(ROOT/'reconciled.json',output)
if __name__=='__main__':main()

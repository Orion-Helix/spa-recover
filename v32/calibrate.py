"""Optional supervised adaptation to the archived V3.1 UI. Reports training fit separately."""
import random
from train import action_loss, decode_check
from vision import *

def main():
    rng=random.Random(32)
    torch.manual_seed(32)
    dest=OUT/'calibrated'
    archive=json.loads((OUT/'v31_transfer.json').read_bytes())['predictions']
    old=[dict(image=r['image'],goal=r['goal'],box=r['box'],target=json.loads(r['expected'])) for r in archive]
    assert len(old)==12 and len({r['image'] for r in old})==6
    replay=[]
    for group,count in [('demos',24),('middle',12)]:
        rows=json.loads((OUT/group/'samples.json').read_bytes())
        replay.extend(rng.sample([r for r in rows if r['split']=='train'],count))
    save(dest/'samples.json',dict(legacy=old,replay=replay))
    frames=Frames()
    data=[frames.encode(Image.open(r['image']),r['goal'],answer(r)) for r in old*3+replay]
    prompts=[frames.encode(Image.open(r['image']),r['goal']) for r in old]
    m=PeftModel.from_pretrained(load('base'),OUT/'extended/adapter',is_trainable=True)
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
    report=dict(initial='runs/v32/extended/adapter',seed=32,lr=5e-5,batch=4,
                legacy_train=12,repetitions=3,replay=36,epochs=[])
    best=-1
    for epoch in range(1,5):
        rng.shuffle(data)
        m.train()
        loss_sum=0
        for j in range(0,len(data),4):
            opt.zero_grad(set_to_none=True)
            loss,_=action_loss(m,frames,data[j:j+4])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=loss.item()
        decoded=decode_check(m,frames,old,prompts)
        hits=sum(p['hit'] for p in decoded)
        save(dest/f'fit_{epoch}.json',decoded)
        record=dict(epoch=epoch,steps=epoch*18,loss=loss_sum/18,legacy_train_hits=hits)
        report['epochs'].append(record)
        print(record,flush=True)
        if hits>best:
            best=hits
            report['best_epoch']=epoch
            m.save_pretrained(dest/'adapter',safe_serialization=True)
        save(dest/'train.json',report)
        if hits==12:break

if __name__=='__main__':main()

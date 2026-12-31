"""Controlled sequential adaptation study, separate from the main SFT/PPO comparison."""
from fit import *
def stage(m,seed,steps,current,past,k,dest):
    # Stage A: only V3.2 and the four new training layouts. Stage B: legacy with or without replay.
    rng=random.Random(seed+(0 if not past else 1000))
    opt=optimizer(m,.0012 if not past else .00018,.00022 if not past else .00004)
    for _ in range(steps):
        items=rng.sample(current,BATCH-k)+rng.sample(past,k)
        rng.shuffle(items)
        loss=supervised(m,items)
        update(m,opt,loss)
    m.dump(dest)
def main():
    enc,g=prepare()
    out=ROOT/'retention'
    scores={}
    for seed in plan['seeds']:
        m=create(enc,seed)
        d=out/str(seed)
        a=prompts(g['train']);b=prompts(g['legacy'])
        stage(m,seed,WARM,a,[],0,d/'before.safetensors')
        for name,k in [('naive',0),('replay',6)]:
            m.restore(d/'before.safetensors')
            stage(m,seed,EXTRA,b,a,k,d/(name+'.safetensors'))
    reg=groups(True)
    enc.preload(reg['known'])
    for seed in plan['seeds']:
        scores[seed]={}
        for name in ['before','naive','replay']:
            m.restore(out/str(seed)/(name+'.safetensors'))
            scores[seed][name]={}
            for group in ['dev','known','legacy']:
                res=m.evaluate(reg[group])
                scores[seed][name][group]=res['metrics']['hits']
                write(out/str(seed)/(name+'_'+group+'.json'),res)
        print(seed,scores[seed],flush=True)
    write(out/'results.json',scores)
if __name__=='__main__':main()

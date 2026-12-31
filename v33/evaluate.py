"""Evaluate frozen policies, including an exact finite-state success probability under sampling."""
from policy import *
from functools import lru_cache

@torch.no_grad()
def sampled(m,rows):
    # Sum the entire 1008-way probability vector over pixels with identical transition semantics.
    items=prompts(rows)
    prob=torch.cat([m(*m.enc.batch(items[i:i+12]))[0].double().softmax(-1).cpu() for i in range(0,len(items),12)])
    totals=[]
    for j,row in enumerate(rows):
        mapping=[]
        for idx in range(N):
            p=pixel(idx)
            mapping.append(control(row,p) if 56<=p[1]<1178 else 'invalid')
        keys=['option-350','option-500','add','miss','invalid']
        masks=torch.tensor([[k==a for a in mapping] for k in keys],dtype=torch.float64)
        mass=(prob[j*6:j*6+6]@masks.T).tolist()
        assert all(abs(sum(r)-1)<1e-6 for r in mass)
        for g in goals:
            @lru_cache(None)
            def chance(s,swap,left):
                if not left:return 0.
                total=0.
                for k,p in zip(keys,mass[states.index(s)*2+goals.index(g)]):
                    if k=='invalid':continue
                    if k=='add' and s:
                        total+=p*int(s==g);continue
                    choice=int(k[7:]) if k.startswith('option-') else s
                    fired=swap and k==f'option-{g}'
                    total+=p*chance(850-g if fired else choice,swap and not fired,left-1)
                return total
            totals.append([chance(0,False,plan['budget']),chance(0,True,plan['budget'])])
    return [sum(a)/len(a) for a in zip(*totals)]
def main():
    g=groups(True)
    enc=Encoder()
    for k in ['legacy','known','new','dev']:enc.preload(g[k])
    m=Actor(enc)
    result={}
    for seed in plan['seeds']:
        result[seed]={}
        for method in ['warm','sft','ppo']:
            folder=ROOT/str(seed)/method
            path=folder/'policy.safetensors'
            m.restore(path)
            res=dict(sha256=digest(path))
            for k in ['legacy','known','new','dev']:
                z=m.evaluate(g[k])
                z['metrics']['sampled_normal'],z['metrics']['sampled_fault']=sampled(m,g[k])
                write(folder/f'{k}.json',z)
                res[k]=z['metrics']
            result[seed][method]=res
            print(seed,method,[res[k]['hits'] for k in ['legacy','known','new','dev']],res['new'],flush=True)
    write(ROOT/'metrics.json',result)
if __name__=='__main__':main()

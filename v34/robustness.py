"""Post-hoc paired stress diagnostic, using frozen numeric key predictions only."""
from audit import root,read,save
from statistics import mean
def chance(p,r):
    # Uniform, independent integer offsets in both axes. No recentering or clipping.
    l,t,right,b=p['box']
    def fraction(z,a,c):
        return max(0,min(c-1,z+r)-max(a,z-r)+1)/(2*r+1)
    return fraction(p['x'],l,right)*fraction(p['y'],t,b)
def main():
    rows=read(root/'keypad.json')
    assert len(rows)==6
    ref=[(p['image'],p['skill'],p['box']) for p in rows[0]['predictions']]
    assert len(ref)==19
    results={}
    for r in (0,48,96,144):
        by_seed={}
        for row in rows:
            ps=row['predictions']
            assert [(p['image'],p['skill'],p['box']) for p in ps]==ref
            by_seed.setdefault(row['seed'],{})[row['method']]=mean(chance(p,r) for p in ps)
        scores={m:mean(b[m] for b in by_seed.values()) for m in ['sft','ppo']}
        results[r]=dict(scores=scores,per_seed=by_seed)
        print(r,scores)
    save(root/'robustness.json',results)
if __name__=='__main__':main()

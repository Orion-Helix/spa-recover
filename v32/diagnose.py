"""Score raw coordinates and a formatting-only control. No model generation here."""
from pathlib import Path
import re,json,collections
out=Path('runs/v32')
def read(name):return json.loads((out/name).read_bytes())
def score(path):
    predicted=json.loads(path.read_bytes())
    rows={(r['image'],r['goal']):r for r in read('demos/samples.json') if r['split']=='valid'}
    assert len(predicted)==len(rows)
    scores=collections.Counter()
    for p in predicted:
        row=rows[p['image'],p['goal']]
        target=json.loads(p['expected'])
        kind='empty' if target['selected']==0 else ('ready' if target['selected']==p['goal'] else 'wrong')
        scores['n']+=1
        scores['strict_json_xy']+=p['pixels'] is not None
        scores['strict_hit']+=p['hit']
        scores[kind+'_n']+=1
        scores[kind+'_hit']+=p['hit']
        text=p['raw'].strip()
        m=re.fullmatch(r'\x60{3}(?:json)?\s*(\{.*\})\s*\x60{3}',text,re.I|re.S)
        if m:text=m[1]
        try:
            d=json.loads(text)
            x,y=d['x'],d['y']
            if not all(type(v) is int and 0<=v<=1000 for v in [x,y]):continue
        except (ValueError,KeyError,TypeError):continue
        scores['relaxed_json_xy']+=1
        for field in ['button','left','selected','target']:
            scores[field+'_match']+=d.get(field)==target[field]
        l,t,r,b=row['box']
        scores['relaxed_hit']+=l<=round(719*x/1000)<r and t<=round(1279*y/1000)<b
    return dict(scores)
if __name__=='__main__':
    result={path.stem:score(path) for path in sorted(out.glob('valid_*.json'))}
    (out/'diagnostics.json').write_text(json.dumps(result,indent=2))
    for k,v in result.items():print(k,v)

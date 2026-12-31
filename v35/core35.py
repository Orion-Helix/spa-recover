"""Experiment constants; no runtime UI state is stored here."""
from pathlib import Path
import hashlib,json
ROOT=Path('runs/v35')
def readj(p):return json.loads(Path(p).read_bytes())
def writej(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=readj('v35/plan.json')
def other(s):return str(int(s)%9+1) if s!='0' else '8'
def boxes():
    ns=readj('runs/v34/probe/keys1.json')
    b={n['id'][-1]:n['box'] for n in ns if n['id'].startswith('timer_setup_digit_')}
    b.update({k:next(n['box'] for n in ns if n['desc']==d) for k,d in [('timer','Timer'),('watch','Stopwatch')]})
    b['erase']=next(n['box'] for n in ns if n['id']=='timer_setup_delete')
    assert len(b)==13
    return b
def center(b):return [(b[0]+b[2])//2,(b[1]+b[3])//2]
def inside(p,b):return b[0]<=p[0]<b[2] and b[1]<=p[1]<b[3]
def decode(p):return next((k for k,b in HIT.items() if inside(p,b)),'miss')
HIT=boxes()

"""Fixed 420 dpi OCR from RGB pixels only. Six digit slots are part of the task-specific interface."""
import numpy as np
from PIL import Image
from core35 import *
def glyphs(im):
    assert im.size==(1080,2400)
    region=np.array(im.crop((0,390,840,509)))[:,:,0]>98
    return np.stack([region[:,x:x+82] for x in (101,184,343,426,609,692)])
def templates():
    a={}
    for s in ('123456','789012','blank'):
        with Image.open(ROOT/'bank'/f'{s}.png') as im:
            for d,g in zip(s if s!='blank' else '000000',glyphs(im)):
                a.setdefault(d,[]).append(g)
    return a
class Reader:
    def __init__(self):self.refs=templates()
    def read(self,im):
        # In this theme the selected tab has a white underline. Unknown tab = no timer text.
        active=np.mean(np.array(im.crop((515,312,710,317)))[:,:,0]>170)>.65
        if not active:return None
        out=''
        for x in glyphs(im):
            loss,d=min((np.mean(x!=g),d) for d,gs in self.refs.items() for g in gs)
            if loss>.14:raise ValueError(f'unreadable timer glyph ({loss:.2f})')
            out+=d
        return out.lstrip('0')
def features(visible,goal):
    # Shared relational features; neither fault status nor the intended recovery action is supplied.
    s=visible or ''
    n=len(s);m=len(goal)
    mismatches=sum(x!=y for x,y in zip(s,goal))+max(n-m,0)
    return [float(visible is not None),n/6,m/6,min(3,mismatches),min(2,max(0,m-n)),min(2,max(0,n-m))]
def candidate(visible,goal):
    # The same templated digit ordering as in V3.4. Even at end-of-string the policy must choose stop.
    return goal[len(visible or '')%len(goal)]
def catalog():
    reader=Reader();obs={}
    for p in sorted((ROOT/'bank').glob('*.png')):
        with Image.open(p) as im:s=reader.read(im)
        k=p.stem
        if k.startswith('return'):assert s in ['',k[6:]],(k,s)
        elif k.startswith('watch') or k=='home':assert s is None,(k,s)
        else:assert s==('' if k in ['blank','reset'] else k),(k,s)
        obs[k]=s
    return obs
if __name__=='__main__':print(catalog())

"""Judge selected membership using independent app-specific pixel calibration. Never used by a policy."""
from protocol import *
from PIL import Image
import numpy as np
def patches(im,app):
    # Sample stable background (Files) or the checkbox (Contacts).
    x=798 if app=='files' else 933
    return np.stack([np.array(im.crop((x-19,y-16,x+19,y+20)).convert('RGB'),dtype=float) for _,y in centers(app)])
class Judge:
    def __init__(self,app):
        self.app=app
        self.on=patches(Image.open(screen(app,31)),app)
        self.off=np.stack([patches(Image.open(screen(app,1<<((j+1)%5))),app)[j] for j in range(5)])
        self.delta=np.abs(self.on-self.off).mean((1,2,3))
        assert self.delta.min()>2,self.delta
    def read(self,p):
        with Image.open(p) as im:
            assert im.size==(1080,2400)
            v=patches(im,self.app)
        a,b=[np.abs(v-z).mean((1,2,3)) for z in (self.on,self.off)]
        if np.max(np.minimum(a,b)/self.delta)>.36:return None
        return sum(1<<i for i in range(5) if a[i]<b[i])
if __name__=='__main__':
    for app in APPS:
        j=Judge(app)
        print(app,j.delta,[(s,j.read(screen(app,s))) for s in range(1,32) if j.read(screen(app,s))!=s])

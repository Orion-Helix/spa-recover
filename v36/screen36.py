"""A shared pixel-only menu detector and vertical alignment for V35's fixed font."""
from spec36 import *
from observe import Reader,np,Image
reader=Reader()
def state(im):
    assert im.width==1080
    a=np.asarray(im.crop((515,150,1030,330)).convert('RGB'))
    panel=a[10:125,100:480].astype('int16')
    if np.mean((np.abs(panel-48)<6).all(axis=2))>.60:return 'MENU'
    line=np.where((a[110:170,:195,0]>170).mean(axis=1)>.80)[0]
    if not len(line):return None
    bottom=260+int(line[-1])+1
    offset=bottom-317
    try:return reader.read(im.crop((0,offset,1080,2400+offset)))
    except ValueError:return 'UNKNOWN'
def point(i,h):
    assert 0<=i<1008
    y,x=divmod(i,24)
    return [round((x+.5)*45),round((y+.5)*h/42)]
if __name__=='__main__':
    for d in (ROOT36/'layout').iterdir():
        for k,expected in [('home',None),('menu','MENU'),('blank','')]:
            actual=state(Image.open(d/(k+'.png')))
            assert actual==expected,(d,k,actual)
    print('screen probes ok')

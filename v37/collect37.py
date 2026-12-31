"""Traverse the non-empty subsets in Gray-code order. All images are real captures."""
from device37 import *
from protocol import *
def layout(app,ns):
    if app=='files':
        bb=[n['box'] for n in ns if n['id']=='item_root']
        items=[n['text'] for n in ns if n['id']=='title']
        assert set(items)==set(files)
    else:
        rows=[n for n in ns if n['id']=='cliv_name_textview']
        items=[n['text'] for n in rows]
        assert items==names
        ys=[(n['box'][1]+n['box'][3])//2 for n in rows]
        gap=ys[1]-ys[0]
        assert all(b-a==gap for a,b in zip(ys,ys[1:]))
        bb=[[0,y-gap//2,1080,y+gap//2] for y in ys]
    assert len(bb)==len(items)==5 and max(b[3] for b in bb)<2100
    return dict(boxes=bb,items=items)
def main():
    verify()
    for app in APPS:
        launch(app)
        ns=dump();d=ROOT/'bank'/app
        if app=='files' and any(n['desc']=='List view' for n in ns):
            tap(app,[950,580]);ns=dump()
        write37(d/'layout.json',layout(app,ns))
        snap(screen(app,0))
        pos=centers(app)
        prev=0
        for i in range(1,32):
            state=i^(i>>1);changed=bits(state^prev)
            assert len(changed)==1
            pt=pos[changed[0]]
            if i==1:longtap(app,*pt)
            else:tap(app,pt,.35)
            snap(screen(app,state))
            prev=state
        ns=dump()
        assert any(n['id'] in ('action_bar_title','selection_count_text') and n['text'].split()[0]=='1' for n in ns)
        print(app,'31 ready',flush=True)
        shell('input','keyevent','BACK')
if __name__=='__main__':main()

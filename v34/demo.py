"""Demonstrations on the training device. XML is never passed into the tap policy."""
from gui import *
def center(n):
    a,b,c,d=n['box'];return [(a+c)//2,(b+d)//2]
def select(nodes,**kw):
    return next(n for n in nodes if all(n[k]==v for k,v in kw.items()))
def snap_nodes(name):
    ns=dump()
    snap(OUT/'probe'/(name+'.png'))
    save(OUT/'probe'/(name+'.json'),ns)
    return ns
def phone(name,number,k):
    guard('contacts')
    type_text('contacts',name)
    ns=snap_nodes('named'+str(k))
    n=select(ns,cls='EditText',text='Phone')
    print('phone',n,flush=True)
    tap('contacts',center(n),.45)
    type_text('contacts',number)
    ns=snap_nodes('ready'+str(k))
    print('fields',[(x['text'],x['box']) for x in ns if x['cls']=='EditText'],flush=True)
    tap('contacts',center(select(ns,id='editor_menu_save_button')),.95)
    inspect_screen('detail'+str(k))
def clock_demo():
    reset('clock');start('clock')
    ns=snap_nodes('home')
    tap('clock',center(select(ns,desc='Timer')),.5)
    ns=snap_nodes('keys0')
    for i,d in enumerate('123456'):
        tap('clock',center(select(ns,id='timer_setup_digit_'+d)))
        snap(OUT/'probe'/f'keys{i+1}.png')
        if i==0:ns=snap_nodes('keys1')
    inspect_screen('finaltimer')
if __name__=='__main__':
    verify()
    if 'phone' in sys.argv:phone('Demo','2025550134',0)
    if 'clock' in sys.argv:clock_demo()

from gui import *
verify()
for _ in range(8):
    if active().startswith(contacts+'/'):break
    if not active().startswith('com.android.permissioncontroller/'):
        try:start('contacts')
        except RuntimeError as e:print(e)
        continue
    nd=dump()
    print([(n['text'],n['id']) for n in nd if n['text']])
    deny=next(n for n in nd if n['id'] in ['permission_deny_button','permission_deny_and_dont_ask_again_button'])
    a,b,c,d1=deny['box']
    shell('input','tap',(a+c)//2,(b+d1)//2)
    time.sleep(.6)
if not active().startswith(contacts+'/'):start('contacts')
ns=inspect_screen('list')
def center(n):
    a,b,c,d=n['box'];return [(a+c)//2,(b+d)//2]
btn=next(n for n in ns if 'create contact' in n['desc'].lower() or 'add contact' in n['desc'].lower() or 'floating_action' in n['id'])
tap('contacts',center(btn),.9)
inspect_screen('form')

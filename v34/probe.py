from gui import *
verify()
for perm in ['READ_CONTACTS','WRITE_CONTACTS']:
    shell('pm','grant',contacts,'android.permission.'+perm)
shell('am','force-stop',contacts)
start('clock')
tap('clock',[610,210],.6)
inspect_screen('timer')
tap('clock',[850,210],.6)
inspect_screen('stopwatch')
start('contacts')
inspect_screen('list')

"""Capture training screenshots inside the dedicated, account-free AndroidWorld device."""
from core35 import *
import sys
sys.path.insert(0,'v34')
from gui import verify,guard,tap,shell,start,reset,snap,time
def key(s):
    x,y=center(HIT[s])
    shell('input','tap',x,y)
    time.sleep(.12)
def record(s):
    time.sleep(.23)
    guard('clock')
    snap(ROOT/'bank'/(s+'.png'))
def clear():
    x,y=center(HIT['erase'])
    shell('input','swipe',x,y,x,y,850);time.sleep(.25)
def main():
    verify()
    shell('wm','density','reset')
    reset('clock');start('clock')
    record('home')
    key('timer');time.sleep(.6)
    record('blank')
    for digits in ('123456','789012'):
        for s in digits:key(s)
        record(digits)
        clear()
    record('reset')
    for n,g in enumerate(plan['train_goals']):
        guard('clock')
        for i,digit in enumerate(g):
            if i==n%3:
                key(other(digit));record(g[:i]+other(digit))
                key('erase')
            key(digit)
            record(g[:i+1])
            if i==1:
                key('watch');time.sleep(.5);record('watch'+g[:i+1])
                key('timer');time.sleep(.55);record('return'+g[:i+1])
            if i==2:
                key(digit);record(g[:i+1]+digit);key('erase')
        clear()
        print('captured',g,flush=True)
    writej(ROOT/'protocol.lock.json',dict(plan=plan,sha=sha('v35/plan.json')))
if __name__=='__main__':main()

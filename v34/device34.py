"""A dedicated, no-account AOSP API 33 device. No access to other attached phones."""
import os,sys,subprocess,time,json
from pathlib import Path
sys.path.insert(0,'v31')
import device as d
d.NAME='AndroidWorldAvd'
d.PORT=5584
d.SERIAL='emulator-5584'
OUT=Path('runs/v34')
OUT.mkdir(parents=True,exist_ok=True)
d.OUT=OUT
# Use V3.1 launch code, changing only our new device profile.
def launch():
    assert d.NAME=='AndroidWorldAvd'
    cfg=d.AVD/(d.NAME+'.avd')/'config.ini'
    if cfg.exists() and 'SPA_Recover' in cfg.read_text():raise ValueError('wrong device')
    d.start({'hw.device.name':'pixel_6','hw.device.manufacturer':'Google','hw.lcd.width':'1080',
             'hw.lcd.height':'2400','hw.lcd.density':'420','skin.name':'1080x2400',
             'skin.path':'1080x2400','disk.dataPartition.size':'6G','hw.ramSize':'4096'})
    verify()
def adb(*args,**kwargs):
    if d.SERIAL!='emulator-5584':raise RuntimeError('bad serial')
    return d.adb(*args,**kwargs)
def verify():
    d.verify()
    assert adb('shell','getprop','ro.build.version.sdk')=='33'
    assert '1080x2400' in adb('shell','wm','size')
def main():
    if 'stop' in sys.argv:
        verify();print(adb('emu','kill'));return
    launch()
    print(adb('shell','pm','list','packages'))
    print('shell',adb('shell','id'))
    for key in ['window_animation_scale','transition_animation_scale','animator_duration_scale']:
        adb('shell','settings','put','global',key,'0')
    adb('shell','settings','put','system','screen_off_timeout','1800000')
    adb('shell','wm','dismiss-keyguard')
    adb('shell','input','keyevent','KEYCODE_HOME')
if __name__=='__main__':main()

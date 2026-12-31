"""Local Android paths. All device actions pinned to one dedicated emulator."""
import subprocess as sp, os, sys,time, re
from pathlib import Path
ROOT=Path('local').resolve()
SDK=ROOT/'android'
JAVA=next((ROOT/'jdk').glob('*/bin/java.exe')).parent.parent
HOME=ROOT/'android-home'
AVD=HOME/'avd'
NAME='SPA_Recover_API33'
PORT=5582
SERIAL=f'emulator-{PORT}'
EMU=SDK/'emulator/emulator.exe'
ADB=SDK/'platform-tools/adb.exe'
OUT=Path('runs/v31')
OUT.mkdir(parents=True,exist_ok=True)
AVD.mkdir(parents=True,exist_ok=True)
os.environ.update(ANDROID_HOME=str(SDK),ANDROID_SDK_ROOT=str(SDK),JAVA_HOME=str(JAVA),
                  ANDROID_USER_HOME=str(HOME),ANDROID_AVD_HOME=str(AVD),
                  ANDROID_EMULATOR_HOME=str(HOME),ANDROID_PREFS_ROOT=str(HOME),
                  ADB_SERVER_SOCKET='tcp:127.0.0.1:5046',
                  ANDROID_ADB_SERVER_PORT='5046',ANDROID_EMULATOR_USE_SYSTEM_LIBS='1')
os.environ['PATH']=os.pathsep.join([str(JAVA/'bin'),str(ADB.parent),str(EMU.parent),os.environ["PATH"]])
def adb(*a,timeout=35,binary=False):
    r=sp.run([str(ADB),'-P','5046','-s',SERIAL,*map(str,a)],stdout=sp.PIPE,timeout=timeout,check=True)
    return r.stdout if binary else r.stdout.decode('utf8',errors='replace').strip()
def verify():
    if adb('emu','avd','name').splitlines()[0].strip()!=NAME:
        raise RuntimeError('Refusing to use another AVD')
    if adb('shell','getprop','ro.kernel.qemu')!='1':raise RuntimeError('Not a test emulator')
def start(profile=None):
    if not (AVD/(NAME+'.ini')).exists():
        directory=AVD/(NAME+'.avd')
        directory.mkdir(exist_ok=True)
        (directory/'config.ini').write_text(
            f'AvdId={NAME}\navd.ini.displayname={NAME}\nabi.type=x86_64\nhw.cpu.arch=x86_64\n'
            'image.sysdir.1=system-images/android-33/default/x86_64/\ntag.id=default\n'
            'tag.display=Default\nhw.gpu.enabled=yes\nhw.gpu.mode=swiftshader\n'
            'hw.mainKeys=no\nhw.dPad=no\nhw.trackBall=no\nhw.sdCard=no\n')
        (AVD/(NAME+'.ini')).write_text(f'avd.ini.encoding=UTF-8\npath={directory}\ntarget=android-33\n')
    cfg=AVD/(NAME+'.avd')/'config.ini'
    options=dict(line.split('=',1) for line in cfg.read_text().splitlines() if '=' in line)
    options={k.strip():v.strip() for k,v in options.items()}
    options.update({'hw.lcd.width':'720','hw.lcd.height':'1280','hw.lcd.density':'320',
                    'hw.ramSize':'3072','hw.cpu.ncore':'4','hw.keyboard':'yes',
                    'hw.audioInput':'no','hw.camera.back':'none','hw.camera.front':'none',
                    'showDeviceFrame':'no','skin.name':'720x1280','skin.path':'720x1280',
                    'disk.dataPartition.size':'3G'})
    if profile:
        options.update(profile)
    cfg.write_text(''.join(f'{k}={v}\n' for k,v in options.items()))
    sp.run([str(EMU),'-accel-check'],timeout=20)
    sp.run([str(ADB),'-P','5046','start-server'],check=True,timeout=20)
    devices=sp.check_output([str(ADB),'-P','5046','devices']).decode()
    if SERIAL not in devices:
        with (OUT/'boot.log').open('wb') as log:
            p=sp.Popen([str(EMU),'-avd',NAME,'-port',str(PORT),'-no-window','-no-audio','-no-snapshot',
                        '-no-boot-anim','-gpu','swiftshader','-no-metrics','-camera-back','none',
                        '-camera-front','none'],stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,
                        creationflags=sp.CREATE_NO_WINDOW)
            print('emulator pid',p.pid,flush=True)
        for i in range(150):
            time.sleep(2)
            if p.poll() is not None:raise RuntimeError((OUT/'boot.log').read_text(errors='replace')[-1500:])
            try:
                if adb('shell','getprop','sys.boot_completed',timeout=6)=='1':break
            except (sp.TimeoutExpired,sp.CalledProcessError):pass
        else:raise TimeoutError('boot')
    verify()
    print('AVD',NAME,adb('shell','getprop','ro.build.version.release'),adb('shell','wm','size'),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['stop']:
        verify()
        print(adb('emu','kill'))
    else:start()

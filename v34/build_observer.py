"""Build the headless test instrumentation with the local Android toolchain."""
from device34 import d,OUT
from pathlib import Path
import subprocess,zipfile
b=d.ROOT/'apk34'
b.mkdir(exist_ok=True)
tools=d.SDK/'build-tools/34.0.0'
api=d.SDK/'platforms/android-33/android.jar'
j=d.JAVA/'bin'
def run(*args):subprocess.run(list(map(str,args)),check=True)
run(tools/'aapt2.exe','link','-I',api,'--manifest','v34/AndroidManifest.xml','-o',b/'base.apk')
run(j/'javac.exe','-encoding','UTF-8','--release','8','-classpath',api,'-d',b,'v34/Inspect.java')
run(j/'java.exe','-cp',tools/'lib/d8.jar','com.android.tools.r8.D8','--lib',api,'--min-api','28',
    '--output',b,b/'lab/spa/awobserver/Inspect.class')
with zipfile.ZipFile(b/'base.apk','a') as z:z.write(b/'classes.dex','classes.dex')
run(tools/'zipalign.exe','-f','4',b/'base.apk',b/'aligned.apk')
key=b/'local-debug.jks'
if not key.exists():
    run(j/'keytool.exe','-genkeypair','-keystore',key,'-alias','test','-storepass','android','-keypass','android',
        '-keyalg','RSA','-dname','CN=Test Observer','-validity','3650')
apk=OUT/'Observer-debug.apk'
run(j/'java.exe','-jar',tools/'lib/apksigner.jar','sign','--ks',key,'--ks-pass','pass:android','--out',apk,b/'aligned.apk')

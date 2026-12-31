from device import ROOT,SDK,JAVA,OUT,sp,Path
b=ROOT/'apk'
b.mkdir(exist_ok=True)
tools=SDK/'build-tools/34.0.0'
api=SDK/'platforms/android-33/android.jar'
j=JAVA/'bin'
def run(*args):
    sp.run(list(map(str,args)),check=True)
run(tools/'aapt2.exe','link','-I',api,'--manifest','v31/AndroidManifest.xml','-o',b/'base.apk')
run(j/'javac.exe','-encoding','UTF-8','--release','8','-classpath',api,'-d',b,'v31/Shop.java')
run(j/'java.exe','-cp',tools/'lib/d8.jar','com.android.tools.r8.D8','--lib',api,'--min-api','28',
    '--output',b,*sorted(b.glob('lab/spa/recover/Shop*.class')))
import zipfile
with zipfile.ZipFile(b/'base.apk','a') as z:z.write(b/'classes.dex','classes.dex')
run(tools/'zipalign.exe','-f','4',b/'base.apk',b/'aligned.apk')
key=b/'local-debug.jks'
if not key.exists():
    run(j/'keytool.exe','-genkeypair','-keystore',key,'-alias','test','-storepass','android',
        '-keypass','android','-keyalg','RSA','-dname','CN=Local Test','-validity','3650')
sign=[j/'java.exe','-jar',tools/'lib/apksigner.jar']
apk=OUT/'SPA-Recover-debug.apk'
run(*sign,'sign','--ks',key,'--ks-pass','pass:android','--out',apk,b/'aligned.apk')
run(*sign,'verify','--verbose',apk)

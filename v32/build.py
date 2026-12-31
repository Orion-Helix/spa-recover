"""Build a separate, offline test APK using v31's checked-in app as its base."""
from pathlib import Path
import sys,subprocess
sys.path.insert(0,'v31')
from device import ROOT
src=Path('v31')
dst=ROOT/'src32'
dst.mkdir(parents=True,exist_ok=True)
Path('runs/v32').mkdir(parents=True,exist_ok=True)
manifest=(src/'AndroidManifest.xml').read_text(encoding='utf8')
(dst/'AndroidManifest.xml').write_text(manifest.replace('lab.spa.recover','lab.spa.vision').replace('SPA Recover','SPA Vision'),encoding='utf8')
java=(src/'Shop.java').read_text(encoding='utf8')
for old,new in [
('package lab.spa.recover','package lab.spa.vision'),
('LinearLayout root;', '''LinearLayout root;
    String[] names={"Lake flask","Trail tumbler","Studio cup","Coast bottle","Metro flask","Cedar tumbler","Haven cup","Dune bottle","Orbit tumbler","Brook cup"};
    String[] tones={"#214B78","#165949","#773B42","#53446E","#2E5770","#89432E","#6D5236","#364D73","#294D56","#6C424D"};
    int variant;
    int hero;
    String name;'''),
('layoutSeed=getIntent().getIntExtra("layout",0)&1;', '''layoutSeed=getIntent().getIntExtra("layout",0);
        variant=(layoutSeed/4)%names.length;
        hero=layoutSeed>=40?140:((layoutSeed%4<2)?100:184);
        name=names[variant]; accent=tones[variant];'''),
('cart==0?"Travel tumbler"', 'cart==0?name'),
('dp(142)','dp(hero)'),
('color("#183B60")','color(accent)'),
('"Navy blue    ·    ¥69.00"','"Insulated steel    ·    ¥69.00"'),
('"Travel tumbler   × 1"','name+"   × 1"'),
('"Navy blue    /    "+cart','"Capacity    /    "+cart'),
('?"":"navy-"+cart','?"":variant+"-"+cart'),
('b.setTextSize(16)','b.setTextSize(19)'),
('label(choice==0?"Choose one capacity":"Selected    "+choice+" mL",15,muted,11,false);',
 'label(choice==0?"Choose one capacity":"Selected    "+choice+" mL",19,ink,11,true);')]:
    if old not in java:raise ValueError(old)
    java=java.replace(old,new)
(dst/'Shop.java').write_text(java,encoding='utf8')
# Use the same local Android toolchain, with independent classes and package.
script=(src/'build.py').read_text(encoding='utf8')
script=script.replace("ROOT/'apk'","ROOT/'apk32'").replace('v31/','local/src32/').replace('lab/spa/recover','lab/spa/vision')
script=script.replace("OUT/'SPA-Recover-debug.apk'","Path('runs/v32/SPA-Vision-debug.apk')")
(dst/'compile_app.py').write_text(script,encoding='utf8')
subprocess.run([sys.executable,str(dst/'compile_app.py')],env={**__import__('os').environ,'PYTHONPATH':str(src.resolve())},check=True)

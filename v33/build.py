"""Generate an isolated Android layout benchmark from the V3.1 shop."""
import json,subprocess,sys,os
from pathlib import Path
sys.path.insert(0,'v31')
from device import ROOT
src=Path('v31')
dst=ROOT/'src33'
dst.mkdir(parents=True,exist_ok=True)
Path('runs/v33').mkdir(parents=True,exist_ok=True)
profiles=json.loads(Path('v33/protocol.json').read_bytes())['profiles']
arr=json.dumps(profiles).replace('[','{').replace(']','}')
manifest=(src/'AndroidManifest.xml').read_text(encoding='utf8')
(dst/'AndroidManifest.xml').write_text(manifest.replace('lab.spa.recover','lab.spa.layout').replace('SPA Recover','SPA Layout'),encoding='utf8')
java=(src/'Shop.java').read_text(encoding='utf8')
for old,new in [
('package lab.spa.recover','package lab.spa.layout'),
('LinearLayout root;', '''LinearLayout root;
    String[] names={"Pebble cup","Pine bottle","Summit cup","Iris flask","Linen bottle","Marina mug"};
    String[] tones={"#61436C","#176750","#645130","#254387","#733343","#315A64"};
    String name;
    int[] shape;
    int[][] profiles='''+arr+';'),
('layoutSeed=getIntent().getIntExtra("layout",0)&1;', '''layoutSeed=getIntent().getIntExtra("layout",60);
        int i=layoutSeed/4-15; shape=profiles[i]; name=names[i]; accent=tones[i];'''),
('cart==0?"Travel tumbler"', 'cart==0?name'),
('dp(142)','dp(shape[0])'),('dp(21),dp(21),dp(21),dp(20)','dp(shape[1]),dp(21),dp(shape[1]),dp(20)'),
('dp(50),9','dp(shape[2]),9'),('dp(52),17','dp(52),shape[3]'),
('lp.weight=1;', 'lp.weight=100+(i==0?shape[4]:-shape[4]);'),
('color("#183B60")','color(accent)'),
('"Navy blue    ·    ¥69.00"','"Insulated steel    ·    ¥69.00"'),
('"Travel tumbler   × 1"','name+"   × 1"'),
('"Navy blue    /    "+cart','"Capacity    /    "+cart'),
('?"":"navy-"+cart','?"":(layoutSeed/4)+"-"+cart'),
('b.setTextSize(16)','b.setTextSize(18)')]:
    assert old in java,old
    java=java.replace(old,new)
(dst/'Shop.java').write_text(java,encoding='utf8')
script=(src/'build.py').read_text(encoding='utf8')
script=script.replace("ROOT/'apk'","ROOT/'apk33'").replace('v31/','local/src33/').replace('lab/spa/recover','lab/spa/layout')
script=script.replace("OUT/'SPA-Recover-debug.apk'","Path('runs/v33/SPA-Layout-debug.apk')")
(dst/'compile_app.py').write_text(script,encoding='utf8')
subprocess.run([sys.executable,str(dst/'compile_app.py')],env={**os.environ,'PYTHONPATH':str(src.resolve())},check=True)

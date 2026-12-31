"""Generate an offline benchmark and paired Android trial viewer from audited data."""
import csv,json
from base64 import b64encode
from audit38 import *
from protocol import boxes
PAGE=Path('V3.8-遗忘与迁移对照.html')
def export(doc):
    with (ROOT/'ablation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['phase','branch','variant','files_pass','contacts_pass','per_app_n','prior_files_lost'])
        for phase in ('offline','prevention'):
            for key,r in doc[phase].items():
                branch,_,arm=key.partition('_')
                out.writerow([phase,branch,arm,r['files'],r['contacts'],216,r['lost']])
    with (ROOT/'device.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['app','case','seed','branch','main','regression','passed','reason','steps','dropped','episode'])
        for (app,c,s,m),r in zip(jobs(),doc['rows']):
            out.writerow([app,c['id'],s,m,int(c in CASES and m in MODES),int(app=='files' and c in lost() and s==38),
                     int(r['passed']),r['reason'],r['steps'],int(r['drop']),(dest(app,c,s,m)/'episode.json').as_posix()])
def main():
    doc=audit()
    export(doc)
    photos={};paths={};logs=[]
    def add(p):
        h=digest(p)
        if h not in photos:photos[h]=b64encode(Path(p).read_bytes()).decode()
        paths[Path(p).as_posix()]=h
    for (app,c,s,m),q in zip(jobs(),doc['rows']):
        d=dest(app,c,s,m)
        r=read(d/'episode.json')
        r['states']=q['states'];r['end']=(d/'end.png').as_posix()
        add(r['target'])
        for p in d.glob('*.png'):add(p)
        logs.append(r)
    payload=dict(offline=doc['offline'],prevention=doc['prevention'],live=doc['live'],
           photos=photos,paths=paths,logs=logs,cases=CASES,regressions=lost(),layouts={a:boxes(a) for a in APPS})
    template=Path('v38/report.html.in').read_text(encoding='utf8')
    style=Path('v37/report.html.in').read_text(encoding='utf8').split('<style>')[1].split('</style>')[0]
    PAGE.write_text(template.replace('__STYLE__',style).replace('__PAYLOAD__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    print(PAGE,len(photos),len(paths),PAGE.stat().st_size)
if __name__=='__main__':main()

"""Self-contained, byte-identical evidence viewer; no external JS dependencies."""
from audit37 import *
from base64 import b64encode
PAGE=Path('V3.7-跨应用自主规划.html')
def main():
    data=audit()
    photos={};paths={};logs=[]
    def add(p):
        h=digest(p)
        if h not in photos:photos[h]=b64encode(Path(p).read_bytes()).decode()
        paths[Path(p).as_posix()]=h
    for (k,app,v,c,s,m),q in zip(schedule(),data['rows']):
        d=folder(k,c,s,m)
        r=read37(d/'episode.json')
        r['states']=q['states'];r['end']=(d/'end.png').as_posix()
        add(r['target'])
        for p in d.glob('*.png'):add(p)
        logs.append(r)
    template=Path('v37/report.html.in').read_text(encoding='utf8')
    payload=dict(stats=data['stats'],photos=photos,paths=paths,logs=logs,cases=CASES,layouts={a:boxes(a) for a in APPS})
    PAGE.write_text(template.replace('__PAYLOAD__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    print(PAGE,len(photos),len(paths),PAGE.stat().st_size)
if __name__=='__main__':main()

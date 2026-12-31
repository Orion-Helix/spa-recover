"""Build an offline comparison viewer from the same 72 matched trials. Deduplicate PNG bytes."""
from check36 import *
import base64
PAGE=Path('V3.6-多种子纠错对照.html')
def build_page():
    result=main()
    data=dict(stats=result['stats'],cases=locked()['cases'],photos={},paths={},logs=[])
    def add(p):
        key=sha(p)
        if key not in data['photos']:
            data['photos'][key]=base64.b64encode(Path(p).read_bytes()).decode()
        data['paths'][Path(p).as_posix()]=key
    for row,(c,cond,m) in zip(result['rows'],schedule(locked())):
        folder=location(c,cond,m)
        r=readj(folder/'episode.json')
        for i,e in enumerate(r['events']):
            add(e['image'])
            if e['menu']:add(folder/f'before{i}.png')
        for e in r['prefix']:
            if 'image' in e:add(e['image'])
        if 'end' in r:add(folder/'end.png')
        data['logs'].append(dict(**r,audit=row))
    text=Path('v36/report.html.in').read_text(encoding='utf8')
    payload=json.dumps(data,separators=(',',':')).replace('</','<\\/')
    PAGE.write_text(text.replace('__DATA__',payload),encoding='utf8')
    print(PAGE,len(data['logs']),len(data['photos']),len(data['paths']),PAGE.stat().st_size)
if __name__=='__main__':build_page()

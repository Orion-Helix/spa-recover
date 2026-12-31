"""Build an offline side-by-side evidence viewer from the verified AVD logs."""
from check35 import main as verify
from core35 import *
import base64
def main():
    stats=verify()['live']
    logs=readj(ROOT/'live/episodes.json')
    imgs={}
    for r in logs:
        r['end']=str(Path(r['events'][-1]['image']).with_name('end.png').as_posix())
        for p in [r['end']]+[e['image'] for e in r['events']+r['prefix'] if 'image' in e]:
            imgs[p]=base64.b64encode(Path(p).read_bytes()).decode()
    result=dict(stats=stats,logs=logs,imgs=imgs,cases=plan['cases'])
    text=Path('v35/report.html.in').read_text(encoding='utf8')
    path=Path('V3.5-动态纠错对照.html')
    path.write_text(text.replace('__PAYLOAD__',json.dumps(result,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    print(path,len(imgs),path.stat().st_size)
if __name__=='__main__':main()

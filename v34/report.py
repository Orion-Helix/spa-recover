"""Standalone case browser with real pre-action screenshots and offline evidence."""
from audit import *
import base64
def main():
    results=check()
    episodes=read(root/'live/episodes.json')
    pictures={}
    for r in episodes:
        for p in [r['end']]+[e['image'] for e in r['events'] if 'image' in e]:
            pictures[p]=base64.b64encode(Path(p).read_bytes()).decode()
    result=dict(rows=episodes,stats=results,photos=pictures)
    text=Path('v34/report.html.in').read_text(encoding='utf8')
    data=json.dumps(result,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    dest=Path('V3.4-AndroidWorld对照.html')
    dest.write_text(text.replace('__MEASURED__',data),encoding='utf8')
    print(dest,dest.stat().st_size,len(pictures))
if __name__=='__main__':main()

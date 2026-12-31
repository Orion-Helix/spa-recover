from pathlib import Path
import hashlib, requests, time, json, sys
from concurrent.futures import ThreadPoolExecutor

def get(url,path,digest=None,size=None):
    if path.exists() and (not size or path.stat().st_size==size):
        if not digest or hashlib.file_digest(path.open("rb"),"sha256").hexdigest()==digest:
            return
    tmp=path.with_suffix(path.suffix+".part")
    for attempt in range(4):
        try:
            start=tmp.stat().st_size if tmp.exists() else 0
            with requests.get(url,headers={"Range":f"bytes={start}-"} if start else {},stream=True,timeout=(15,55)) as r:
                print(path.name,r.status_code,start,flush=True)
                if not r.ok: raise ValueError(f'HTTP {r.status_code}')
                with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
            if size and tmp.stat().st_size!=size: raise ValueError(f'size {tmp.stat().st_size}')
            if digest and hashlib.file_digest(tmp.open("rb"),"sha256").hexdigest()!=digest: raise ValueError("digest")
            tmp.replace(path)
            print(path.name,path.stat().st_size,flush=True)
            return
        except Exception as e:
            print(type(e).__name__,str(e)[:90],flush=True)
            if attempt==3:raise RuntimeError(path.name) from None
            time.sleep(2+attempt)

if __name__=='__main__':
    model="Qwen/Qwen2.5-0.5B-Instruct"
    base=Path("local/qwen")
    base.mkdir(parents=True,exist_ok=True)
    revision='7ae557604adf67be50417f59c2c2f167def9a775'
    meta=requests.get(f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true",timeout=20).json()
    sha=meta['sha']
    assert sha==revision
    print(sha,flush=True)
    (base/'source.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    def download(row):
        name=row['rfilename']
        if name in ('config.json','generation_config.json','merges.txt','vocab.json','model.safetensors','tokenizer.json','tokenizer_config.json','LICENSE'):
            get(f"https://huggingface.co/{model}/resolve/{sha}/{name}",base/name,row.get('lfs',{}).get('sha256'),row.get('size'))
    with ThreadPoolExecutor(4) as pool: list(pool.map(download,meta['siblings']))

"""Recover incomplete large downloads in verified, restartable byte ranges."""
import requests,hashlib,shutil,os,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base=Path('local/qwen-vl')
parts=base/'chunks'
parts.mkdir(exist_ok=True)
meta=json.loads((base/'source.json').read_text())
revision=Path('v32/revision.txt').read_text().strip()
assert meta['sha']==revision
chunk=32*1024*1024
shards=[f for f in meta['siblings'] if f['rfilename'].endswith('.safetensors')]
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def block(task):
    name,n,first,last=task
    target=parts/f'{name}.{n:04}'
    if target.exists() and target.stat().st_size==last-first+1:return
    tmp=target.with_suffix(target.suffix+'.tmp')
    for attempt in range(8):
        try:
            with requests.get('https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/'+revision+'/'+name,
                              headers={'Range':f'bytes={first}-{last}'},stream=True,timeout=(20,55)) as r:
                if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {first}-{last}/'):
                    raise IOError(r.status_code)
                with tmp.open('wb') as f:
                    for data in r.iter_content(1024*512): f.write(data)
            if tmp.stat().st_size!=last-first+1:raise IOError('partial')
            tmp.replace(target)
            return
        except Exception as e:
            print(n,type(e).__name__,attempt,flush=True)
            if attempt>=7:raise
            time.sleep(2+attempt)
jobs=[]
for row in shards:
    name=row['rfilename']
    final=base/name
    if final.exists() and digest(final)==row['lfs']['sha256']:continue
    source=base/(name+'.part')
    done=source.stat().st_size//chunk if source.exists() else 0
    print(name,'reused blocks',done)
    if done:
        with source.open('rb') as f:
            for n in range(done):
                part=parts/f'{name}.{n:04}'
                part.write_bytes(f.read(chunk))
    for n,first in enumerate(range(0,row['size'],chunk)):
        if n>=done:jobs.append((name,n,first,min(row['size'],first+chunk)-1))
jobs.sort(key=lambda j:j[1],reverse=True)
with ThreadPoolExecutor(14) as pool:
    for i,_ in enumerate(pool.map(block,jobs)):
        if i%10==0:print(i+1,len(jobs),flush=True)
for row in shards:
    name=row['rfilename']
    final=base/name
    if not final.exists():
        tmp=base/(name+'.assembled')
        with tmp.open('wb') as f:
            for n,_ in enumerate(range(0,row['size'],chunk)):
                with (parts/f'{name}.{n:04}').open('rb') as src:shutil.copyfileobj(src,f)
        if digest(tmp)!=row['lfs']['sha256']:raise ValueError('checksum failed: '+name)
        tmp.replace(final)
    assert digest(final)==row['lfs']['sha256']
    print(name,final.stat().st_size,'verified')

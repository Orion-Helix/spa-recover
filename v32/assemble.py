"""Combine available verified byte ranges with any contiguous download prefix."""
from pathlib import Path
import hashlib,json,shutil,time
root=Path('local/qwen-vl')
meta=json.loads((root/'source.json').read_text())
size=32*1024*1024
def check(path,row):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==row['lfs']['sha256']
def assemble(row):
    name=row['rfilename']
    final=root/name
    if final.exists():return row['size']
    part=root/(name+'.part')
    n=part.stat().st_size if part.exists() else 0
    start=n//size
    files=[]
    good=start*size
    for k in range(start,(row['size']+size-1)//size):
        chunk=root/'chunks'/f'{name}.{k:04}'
        if chunk.is_file() and chunk.stat().st_size==min(size,row['size']-size*k):
            files.append(chunk)
            good+=chunk.stat().st_size
    if good==row['size']:
        tmp=root/(name+'.joined')
        with tmp.open('wb') as dst:
            if start:
                with part.open('rb') as src:
                    for k in range(start):dst.write(src.read(size))
            for path in files:
                with path.open('rb') as f:shutil.copyfileobj(f,dst)
        if not check(tmp,row):raise ValueError('bad checksum')
        if not final.exists():tmp.replace(final)
    return good

if __name__=='__main__':
    rows=[f for f in meta['siblings'] if f['rfilename'].endswith('.safetensors')]
    for i in range(180):
        try:
            sizes=[assemble(r) for r in rows]
            if i%3==0:print('Reusable bytes',sizes,flush=True)
            if all((root/r['rfilename']).exists() for r in rows):break
        except FileNotFoundError:pass
        time.sleep(10)
    for r in rows:
        if not check(root/r['rfilename'],r):raise ValueError('bad checksum')
    print('Both model shards verified.')

"""Download only configuration, tokenizer and safetensors from official Qwen."""
import sys, json, hashlib, requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, 'v22')
from fetch import get
base=Path('local/qwen-vl')
base.mkdir(exist_ok=True,parents=True)
repo="Qwen/Qwen2.5-VL-3B-Instruct"
lock=Path('v32/revision.txt')
rev=('/revision/'+lock.read_text().strip()) if lock.exists() else ''
resp=requests.get('https://huggingface.co/api/models/'+repo+rev+'?blobs=true',timeout=40)
resp.raise_for_status()
meta=resp.json()
sha=meta['sha']
if lock.exists():assert sha==lock.read_text().strip()
lock.write_text(sha)
(base/'source.json').write_text(json.dumps(meta,indent=2))
def grab(row):
    name=row['rfilename']
    if "/" in name or "\\" in name or not (name.endswith(('.safetensors','.json','.jinja')) or name in ('LICENSE','merges.txt')):return
    get(f'https://huggingface.co/{repo}/resolve/{sha}/{name}',base/name,row.get('lfs',{}).get('sha256'),row['size'])
print(sha,[(x['rfilename'],x['size']) for x in meta['siblings']],flush=True)
with ThreadPoolExecutor(5) as p:list(p.map(grab,meta['siblings']))
print('Verified all shards',flush=True)

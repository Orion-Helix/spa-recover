"""Restore the pinned upstream checkout in local/. Run inside local/awenv."""
import hashlib,io,json,subprocess,sys,zipfile
from pathlib import Path
import requests
sha=json.loads(Path('v34/plan.json').read_bytes())['revision']
local=Path('local')
pointer=local/'aw-path.txt'
source=local/(pointer.read_text().strip() if pointer.exists() else 'android_world-'+sha)
if not source.exists():
    response=requests.get('https://codeload.github.com/google-research/android_world/zip/'+sha,timeout=180)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        assert z.comment.decode()==sha
        assert all(n.startswith('android_world-'+sha+'/') and '..' not in n and '\\' not in n for n in z.namelist())
        z.extractall(local)
    source=local/('android_world-'+sha)
    pointer.write_text(source.name)
proof=Path('runs/v34/source.json')
if proof.exists():
    for f,h in json.loads(proof.read_bytes())['files'].items():
        assert hashlib.sha256((source/f).read_bytes()).hexdigest()==h,f
args=['android_world/task_evals/information_retrieval/proto/'+s+'.proto' for s in ['state','task']]
subprocess.run([sys.executable,'-m','grpc_tools.protoc','-I.','--python_out=.']+args,cwd=source,check=True)
sys.path.insert(0,str(source.resolve()))
from android_world.task_evals.single import contacts,clock
print(sha,contacts.ContactsAddContact,clock.ClockTimerEntry,clock.ClockStopWatchRunning)

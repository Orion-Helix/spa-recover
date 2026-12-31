"""Install only the Google packages listed below, from official stable SDK feeds."""
import sys, zipfile, requests, concurrent.futures, hashlib, shutil
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
sys.path.insert(0,'v22')
from fetch import get
root=Path('local/android')
feed='https://dl.google.com/android/repository/'
wanted=['platform-tools','emulator','system-images;android-33;default;x86_64',
        'build-tools;34.0.0','platforms;android-33','cmdline-tools;latest']

def install(job):
    name,url,size,checksum=job
    target=root.joinpath(*name.split(';'))
    if (target/'source.properties').exists():return
    archive=Path('local')/url.split('/')[-1]
    get(url,archive,size=int(size))
    with archive.open('rb') as f:
        if hashlib.file_digest(f,'sha1').hexdigest()!=checksum:
            raise ValueError('Bad checksum '+name)
    with zipfile.ZipFile(archive) as z:
        files=[n for n in z.namelist() if n.endswith('source.properties') and n.count('/')==1]
        if not files:raise ValueError(z.namelist()[:5])
        prefix=files[0].split('/')[0]+'/'
        for n in z.namelist():
            if not n.startswith(prefix) or n.endswith('/') or n==files[0]:continue
            p=target/n[len(prefix):]
            if not p.resolve().is_relative_to(target.resolve()):raise ValueError(n)
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
        (target/'source.properties').write_bytes(z.read(files[0]))
    print('installed',name,flush=True)

if __name__=='__main__':
    if '--accepted-android-sdk-license' not in sys.argv:raise SystemExit("Review https://developer.android.com/studio/terms first.")
    jobs=[]
    for kind,base,xml in [('repo',feed,'repository2-3.xml'),('image',feed+'sys-img/android/','sys-img2-3.xml')]:
        path=Path('local/'+kind+'.xml')
        if not path.exists():get(base+xml,path)
        for p in ET.parse(path).getroot().findall('remotePackage'):
            name=p.get('path')
            if name not in wanted:continue
            if p.find('channelRef') is not None and p.find('channelRef').get('ref')!='channel-0':continue
            if p.find('uses-license').get('ref')!='android-sdk-license':raise ValueError('unexpected terms')
            for a in p.findall('archives/archive'):
                if a.findtext('host-os') in (None,'windows'):
                    jobs.append((name,base+a.findtext('complete/url'),a.findtext('complete/size'),a.findtext('complete/checksum')))
    assert sorted(j[0] for j in jobs)==sorted(wanted)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(install,jobs))

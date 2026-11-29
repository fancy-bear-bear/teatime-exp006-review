"""Fetch author checkpoints as a separate evaluation control, not retraining.

Range extraction avoids downloading duplicated PLYs and demo renders. Every
selected member is CRC-checked by zipfile and SHA256-recorded after extraction.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import struct
import threading
import time
import urllib.request
import zipfile


ROOT=Path('E:/langsplat-data/official/author-reference')
MODEL_ID='1W25-KvuRlhqczwjXIkqPGsyWy-D5zkds'
AE_ID='1W0cH9_X18M2D3-al8pFd9O0ukT5qteFt'


def url(file_id):return 'https://drive.usercontent.google.com/download?id='+file_id+'&export=download&confirm=t'


def get_range(file_id,start,end):
    for attempt in range(6):
        try:
            request=urllib.request.Request(url(file_id)+'&range_start='+str(start)+'&attempt='+str(attempt),headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=90) as response:
                if response.status!=206:raise ValueError('Range request was not honored')
                if not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError('Wrong byte range')
                payload=response.read()
            if len(payload)!=end-start+1:raise ValueError('Truncated byte range')
            return payload
        except Exception:
            if attempt==5:raise
            time.sleep(min(2**attempt,15))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    size=3462757264
    tail=get_range(MODEL_ID,size-65536,size-1)
    position=tail.rfind(b'PK\x05\x06')
    if position<0:raise ValueError('ZIP directory missing')
    eocd=struct.unpack_from('<4s4H2IH',tail,position)
    central_start=eocd[6]
    cache=ROOT/'model.range-cache'
    with cache.open('wb') as f:f.seek(central_start);f.write(get_range(MODEL_ID,central_start,size-1))
    with zipfile.ZipFile(cache) as archive:
        selected=[i for i in archive.infolist() if i.filename.endswith(('chkpnt30000.pth','cfg_args','cameras.json'))]
    (ROOT/'selected-files.json').write_text(json.dumps([i.filename for i in selected],indent=2))
    bounds=[]
    for member in selected:
        start=member.header_offset
        end=min(start+30+len(member.filename.encode())+len(member.extra)+member.compress_size+128,central_start)
        bounds.extend((a,min(a+4*1024**2,end)-1) for a in range(start,end,4*1024**2))
    lock=threading.Lock();complete=0
    def fetch(bound):
        nonlocal complete
        a,b=bound;payload=get_range(MODEL_ID,a,b)
        with lock,cache.open('r+b') as f:
            f.seek(a);f.write(payload);complete+=1
            if complete%10==0:print('Downloaded chunks',complete,'/',len(bounds),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,bounds))
    records=[]
    with zipfile.ZipFile(cache) as archive:
        for member in selected:
            destination=(ROOT/member.filename).resolve()
            if ROOT.resolve() not in destination.parents:raise ValueError('Unsafe archive member')
            archive.extract(member,ROOT)
            records.append({'member':member.filename,'crc32':member.CRC,'sha256':hashlib.sha256(destination.read_bytes()).hexdigest()})
    ae_zip=ROOT/'author-ae.zip';ae_zip.write_bytes(get_range(AE_ID,0,1561333))
    with zipfile.ZipFile(ae_zip) as archive:
        for member in archive.infolist():
            if Path(member.filename).name=='best_ckpt.pth':
                content=archive.read(member)
                (ROOT/'best_ckpt.pth').write_bytes(content)
                records.append({'member':'best_ckpt.pth','sha256':hashlib.sha256(content).hexdigest()})
    (ROOT/'provenance.json').write_text(json.dumps({'scope':'author-provided evaluation control; not our training results',
        'model_url':url(MODEL_ID),'ae_url':url(AE_ID),'records':records},indent=2))
    print('Author reference extracted and verified',flush=True)


if __name__=='__main__':main()

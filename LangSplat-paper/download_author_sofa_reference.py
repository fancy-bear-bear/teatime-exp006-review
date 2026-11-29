"""Separate author sofa reference for validating the paper-rule evaluator."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import struct
import threading
import urllib.request
import zipfile
from download_author_reference import get_range,url


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):value.update(chunk)
    return value.hexdigest()


def main():
    model_id='1qHL2MNcu91FDmVNO_nNMUrEjMmBh7wP1';ae_id='162JLKqGL5-bQno53aMjXb5eCJtwj1qHJ'
    root=Path('E:/langsplat-data/official/author-sofa-reference');root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url(model_id),headers={'Range':'bytes=-65536'}),timeout=30) as r:
        tail=r.read();size=int(r.headers['Content-Range'].split('/')[-1])
    e=struct.unpack_from('<4s4H2IH',tail,tail.rfind(b'PK\x05\x06'));central_start=e[6]
    cache=root/'model.range-cache'
    with cache.open('wb') as f:f.seek(central_start);f.write(get_range(model_id,central_start,size-1))
    with zipfile.ZipFile(cache) as z:
        selected=[i for i in z.infolist() if i.filename.endswith(('chkpnt30000.pth','cfg_args','cameras.json'))]
        ply_metadata=[{'name':i.filename,'size':i.file_size,'crc32':i.CRC} for i in z.infolist() if i.filename.endswith('point_cloud.ply')]
    lock=threading.Lock();done=[0]
    bounds=[]
    for item in selected:
        end=item.header_offset+30+len(item.filename.encode())+len(item.extra)+item.compress_size+128
        bounds.extend((a,min(a+4*1024**2,end)-1) for a in range(item.header_offset,end,4*1024**2))
    def fetch(bound):
        a,b=bound;payload=get_range(model_id,a,b)
        with lock,cache.open('r+b') as f:
            f.seek(a);f.write(payload);done[0]+=1
            if done[0]%10==0:print('Author sofa chunks',done[0],'/',len(bounds),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,bounds))
    records=[]
    with zipfile.ZipFile(cache) as z:
        for item in selected:
            target=(root/item.filename).resolve()
            if root.resolve() not in target.parents:raise ValueError('Unsafe archive path')
            z.extract(item,root);records.append({'name':item.filename,'crc32':item.CRC,'sha256':digest(target)})
    with urllib.request.urlopen(urllib.request.Request(url(ae_id),headers={'Range':'bytes=0-0'}),timeout=30) as r:
        r.read();ae_size=int(r.headers['Content-Range'].split('/')[-1])
    ae=root/'ae.zip';ae.write_bytes(get_range(ae_id,0,ae_size-1))
    with zipfile.ZipFile(ae) as z:
        member=next(i for i in z.infolist() if Path(i.filename).name=='best_ckpt.pth')
        (root/'best_ckpt.pth').write_bytes(z.read(member))
    (root/'provenance.json').write_text(json.dumps({'scope':'author reference, not our training',
        'model_url':url(model_id),'ae_url':url(ae_id),'records':records,'geometry_ply_metadata':ply_metadata},indent=2))
    print('Author sofa reference complete',flush=True)


if __name__=='__main__':main()

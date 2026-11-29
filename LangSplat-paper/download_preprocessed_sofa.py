"""Download the author's complete preprocessed scene, including RGB init and GT."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import zipfile
from download_author_reference import get_range


root=Path('E:/langsplat-data/official/preprocessed');root.mkdir(parents=True,exist_ok=True)
archive=root/'sofa-author-preprocessed.zip'
size=737798129
file_id='1z_pEeqNlEJTcf0_RegoRbcNadu1CKWoi'
if not archive.exists() or archive.stat().st_size!=size:
    with archive.open('wb') as f:f.truncate(size)
    lock=threading.Lock();done=[0]
    def fetch(bound):
        a,b=bound;data=get_range(file_id,a,b)
        with lock,archive.open('r+b') as f:
            f.seek(a);f.write(data);done[0]+=1
            if done[0]%10==0:print('Preprocessed scene chunks',done[0],flush=True)
    bounds=[(a,min(a+4*1024**2,size)-1) for a in range(0,size,4*1024**2)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,bounds))
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        target=(root/info.filename).resolve()
        if root.resolve() not in target.parents:raise ValueError('Unsafe archive path')
    z.extractall(root)  # CRC verification occurs for every member.
record={'source':'https://drive.google.com/file/d/'+file_id+'/view',
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'scope':'author-preprocessed inputs and RGB initialization, not our trained language model',
        'scene':str(root/'sofa'),'views':len(list((root/'sofa/images').glob('*')))}
(root/'sofa-source.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))

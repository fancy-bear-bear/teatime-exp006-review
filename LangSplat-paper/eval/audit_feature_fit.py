"""GT-conditioned feature-fit diagnostics; no model or threshold selection."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from autoencoder.model import Autoencoder

root=Path('E:/langsplat-data/official');data=root/'preprocessed/sofa'
torch.set_num_threads(1);models={};rows=[]
for name,path in [('author',root/'author-sofa-reference/best_ckpt.pth'),('self',Path('../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth'))]:
    m=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    m.load_state_dict(torch.load(path,map_location='cuda'));models[name]=m
with torch.no_grad():
    for view in ['02','04','10','15','22']:
        raw=torch.from_numpy(np.load(data/'language_features'/(view+'_f.npy'))).float().cuda()
        seg=np.load(data/'language_features'/(view+'_s.npy'))[1:4,::8,::8]
        for name,m in models.items():
            encoded=m.encode(raw)
            base=root/('author-control/sofa-latents' if name=='author' else 'trained/sofa-latents')
            for level in [1,2,3]:
                pred=torch.from_numpy(np.load(base/f'level_{level}'/(view+'.npy'))[::8,::8].copy()).cuda()
                index=torch.from_numpy(seg[level-1].astype(np.int64).copy()).cuda();valid=index>=0
                target=encoded[index];raw_target=raw[index]
                decoded=m.decode(pred.reshape(-1,3)).reshape(*index.shape,512)
                target_decoded=m.decode(target.reshape(-1,3)).reshape(*index.shape,512)
                mse=(pred-target).square().mean(-1)
                cosine=torch.nn.functional.cosine_similarity(decoded,raw_target,dim=-1)
                codec_cosine=torch.nn.functional.cosine_similarity(target_decoded,raw_target,dim=-1)
                for file in (data/'segmentations'/view).glob('*.png'):
                    gt=np.asarray(Image.open(file))[:,:,3]>0
                    gt=cv2.resize(gt.astype(np.uint8),(1440,1080),interpolation=cv2.INTER_NEAREST)[::8,::8]>0
                    mask=torch.from_numpy(gt.copy()).cuda()&valid
                    if mask.any():rows.append({'view':view,'model':name,'level':level,'query':file.stem,'pixels':int(mask.sum()),
                        'latent_mse':float(mse[mask].mean()),'rendered_to_raw_cosine':float(cosine[mask].mean()),
                        'codec_to_raw_cosine':float(codec_cosine[mask].mean())})
report={'scope':'stride8 GT-conditioned diagnostics, all levels reported, no GT model selection','rows':rows}
out=root/'author-control/remaining-gap-audit/feature-fit.json';out.write_text(json.dumps(report,indent=2))
for query in ['Gundam','grey sofa']:
    for name in models:
        rr=[r for r in rows if r['model']==name and r['query']==query and r['level']==3];n=sum(r['pixels'] for r in rr)
        print(query,name,{k:sum(r[k]*r['pixels'] for r in rr)/n for k in ['latent_mse','rendered_to_raw_cosine','codec_to_raw_cosine']})

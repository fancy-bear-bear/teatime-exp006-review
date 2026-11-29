"""Compare resource coordinate systems without GT masks, queries or IoU."""
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from autoencoder.model import Autoencoder

root=Path('E:/langsplat-data/official');data=root/'preprocessed/sofa'
torch.set_num_threads(1)
paths={'author_sofa':root/'author-sofa-reference/best_ckpt.pth',
       'author_teatime_negative_control':root/'author-reference/best_ckpt.pth',
       'self_sofa':Path('../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth')}
codecs={}
for name,path in paths.items():
    m=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    m.load_state_dict(torch.load(path,map_location='cuda'));codecs[name]=m
rows=[];render_rows=[]
with torch.no_grad():
    for file in sorted((data/'language_features').glob('*_f.npy')):
        view=file.name.split('_')[0]
        raw=torch.from_numpy(np.load(file)).float().cuda()
        supplied=torch.from_numpy(np.load(data/'language_features_dim3'/file.name)).float().cuda()
        own=torch.from_numpy(np.load(data/'language_features_dim3_retrained'/file.name)).float().cuda()
        banks={'supplied_latent':supplied,'self_stored_latent':own}
        for name,m in codecs.items():
            encoded=m.encode(raw);banks[name+'_encoded']=encoded
            rows.append({'view':view,'codec':name,'vectors':len(raw),
                'max_abs_encoded_minus_supplied':float((encoded-supplied).abs().max()),
                'encoded_supplied_mse':float((encoded-supplied).square().mean()),
                'max_abs_encoded_minus_self_stored':float((encoded-own).abs().max()),
                'encode_decode_raw_cosine':float(torch.nn.functional.cosine_similarity(m.decode(encoded),raw).mean()),
                'decode_supplied_raw_cosine':float(torch.nn.functional.cosine_similarity(m.decode(supplied),raw).mean())})
        if view not in ['02','04','10','15','22']:continue
        seg=np.load(data/'language_features'/(view+'_s.npy'))[1:4,::8,::8]
        for scope,folder in [('author',root/'author-control/sofa-latents'),('self',root/'trained/sofa-latents')]:
            for level in (1,2,3):
                pred=torch.from_numpy(np.load(folder/f'level_{level}'/(view+'.npy'))[::8,::8].copy()).cuda()
                index=torch.from_numpy(seg[level-1].copy()).long().cuda();valid=index>=0
                for bank_name,bank in banks.items():
                    target=bank[index[valid]];value=pred[valid]
                    render_rows.append({'view':view,'scope':scope,'level':level,'target_bank':bank_name,
                        'pixels':len(value),'mse':float((value-target).square().mean()),
                        'cosine':float(torch.nn.functional.cosine_similarity(value,target).mean())})
summary={}
for scope in ('author','self'):
    summary[scope]={}
    for bank in banks:
        selection=[r for r in render_rows if r['scope']==scope and r['target_bank']==bank]
        summary[scope][bank]={k:sum(r[k]*r['pixels'] for r in selection)/sum(r['pixels'] for r in selection)
                             for k in ('mse','cosine')}
codec_summary={name:{k:sum(r[k]*r['vectors'] for r in rows if r['codec']==name)/sum(r['vectors'] for r in rows if r['codec']==name)
                     for k in ('encoded_supplied_mse','encode_decode_raw_cosine','decode_supplied_raw_cosine')}
               for name in codecs}
report={'scope':'coordinate correspondence diagnostic only; no GT masks/text queries/threshold tuning',
    'all_views':28,'codec_summary':codec_summary,'render_summary':summary,'codec_rows':rows,'render_rows':render_rows}
out=root/'author-control/chain-audit/codec-correspondence.json';out.write_text(json.dumps(report,indent=2))
print(json.dumps({'codec_summary':codec_summary,'render_summary':summary},indent=2))

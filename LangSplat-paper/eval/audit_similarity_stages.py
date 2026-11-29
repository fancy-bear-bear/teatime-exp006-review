"""Fixed-grid diagnostic of text margins across compression and rendering."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import open_clip
import torch
from evaluate_iou_loc import OpenCLIPNetwork
from autoencoder.model import Autoencoder

torch.set_num_threads(1)
root=Path('E:/langsplat-data/official');data=root/'preprocessed/sofa'
factory=open_clip.create_model_and_transforms
def local(*a,**kw):
    kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
    return factory(*a,**kw)
open_clip.create_model_and_transforms=local
try:clip=OpenCLIPNetwork('cuda')
finally:open_clip.create_model_and_transforms=factory
queries=(data/'segmentations/classes.txt').read_text().splitlines();clip.set_positives(queries)
codecs={}
for name,path in [('author',root/'author-sofa-reference/best_ckpt.pth'),
                  ('self',Path('../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth'))]:
    m=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    m.load_state_dict(torch.load(path,map_location='cuda'));codecs[name]=m
reference=json.loads((root/'author-control/class-distributions/report.json').read_text())
selected={(r['mode'],r['view'],r['query']):r['level'] for r in reference['per_view_per_level'] if r['selected_without_GT']}
rows=[];formula_errors=[]
with torch.no_grad():
    for view in ['02','04','10','15','22']:
        raw=torch.from_numpy(np.load(data/'language_features'/(view+'_f.npy'))).float().cuda()
        seg=np.load(data/'language_features'/(view+'_s.npy'))[1:4,::8,::8].astype(np.int64)
        banks={'raw_CLIP':raw}
        for name,m in codecs.items():banks[name+'_codec']=m.decode(m.encode(raw))
        for stage in ['raw_CLIP','author_codec','self_codec','author_render','self_render']:
            for level in (1,2,3):
                index=torch.from_numpy(seg[level-1].copy()).long().cuda();valid=index>=0
                if stage.endswith('render'):
                    name=stage.split('_')[0];base=root/('author-control/sofa-latents' if name=='author' else 'trained/sofa-latents')
                    latent=torch.from_numpy(np.load(base/f'level_{level}'/(view+'.npy'))[::8,::8].copy()).cuda()
                    values=codecs[name].decode(latent.reshape(-1,3)).reshape(*index.shape,512)
                else:values=banks[stage][index]
                flat=values[valid];neg=flat@clip.neg_embeds.float().T
                best_neg,winner=neg.max(dim=1);pos=flat@clip.pos_embeds.float().T
                for q,query in enumerate(queries):
                    margin=pos[:,q]-best_neg;prob=torch.sigmoid(10*margin)
                    original=clip.get_relevancy(flat,q)[:,0]
                    formula_errors.append(float((prob-original).abs().max()))
                    gt=np.asarray(Image.open(data/'segmentations'/view/(query+'.png')))[:,:,3]>0
                    gt=cv2.resize(gt.astype(np.uint8),(1440,1080),interpolation=cv2.INTER_NEAREST)[::8,::8]>0
                    target=torch.from_numpy(gt.copy()).cuda()[valid]
                    # Keep both level and valid-pixel set fixed across all stages.
                    selector='raw_CLIP'
                    for region,mask in [('object',target),('background',~target)]:
                        if not mask.any():continue
                        rows.append({'view':view,'stage':stage,'level':level,'query':query,'region':region,
                            'selected_for_summary':selected[(selector,view,query)]==level,
                            'pixels':int(mask.sum()),'positive_cosine':float(pos[:,q][mask].mean()),
                            'strongest_negative_cosine':float(best_neg[mask].mean()),
                            'margin':float(margin[mask].mean()),'relevancy':float(prob[mask].mean()),
                            'above_fixed_threshold':float((prob[mask]>.4).float().mean()),
                            'strongest_negative_counts':torch.bincount(winner[mask],minlength=4).cpu().tolist()})
        print('Stage audit',view,flush=True)
summary=[]
for stage in ['raw_CLIP','author_codec','self_codec','author_render','self_render']:
    for query in queries:
        for region in ['object','background']:
            rr=[r for r in rows if r['stage']==stage and r['query']==query and r['region']==region and r['selected_for_summary']]
            total=sum(r['pixels'] for r in rr)
            summary.append({'stage':stage,'query':query,'region':region,'sampled_pixels':total,
                **{k:sum(r[k]*r['pixels'] for r in rr)/total for k in ['positive_cosine','strongest_negative_cosine','margin','relevancy','above_fixed_threshold']},
                'strongest_negative_counts':np.sum([r['strongest_negative_counts'] for r in rr],axis=0).tolist()})
report={'scope':'diagnostic, grid stride8 set before GT; no training/query/threshold tuning',
    'codec_selection':'raw-CLIP GT-free selected level and valid SAM pixels reused at ALL stages; these are matched diagnostics, not official performance',
    'formula':'relevancy = sigmoid(10*(positive cosine - max negative cosine))',
    'threshold_margin':float(np.log(.4/.6)/10),'negative_words':list(clip.negatives),
    'max_formula_difference_to_upstream':max(formula_errors),'summary':summary,'per_view_per_level':rows}
assert max(formula_errors)<1e-6
out=root/'author-control/class-distributions/similarity-stages.json';out.write_text(json.dumps(report,indent=2))
print('Saved',out,flush=True)

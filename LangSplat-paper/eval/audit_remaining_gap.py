"""Fixed-profile paired audit; no threshold changes or GT-selected models."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import open_clip
import torch
from evaluate_iou_loc import OpenCLIPNetwork
from evaluate_streamed import score_latents
from evaluate_3dovs_original import calibrated_selection
from autoencoder.model import Autoencoder

torch.set_num_threads(1);root=Path('E:/langsplat-data/official');data=root/'preprocessed/sofa'
out=root/'author-control/remaining-gap-audit';out.mkdir(exist_ok=True)
queries=(data/'segmentations/classes.txt').read_text().splitlines()
paths={'author':root/'author-control/sofa-calibrated-diagnostic','self':root/'trained/sofa-calibrated-diagnostic'}
metrics={k:json.loads((p/'metrics.json').read_text()) for k,p in paths.items()}
lookup={k:{(r['view'],r['query']):r for r in m['rows']} for k,m in metrics.items()}
factory=open_clip.create_model_and_transforms
def local(*a,**kw):
    kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin';return factory(*a,**kw)
open_clip.create_model_and_transforms=local
try:clip=OpenCLIPNetwork('cuda')
finally:open_clip.create_model_and_transforms=factory
clip.set_positives(queries);codecs={}
for name,path in [('author',root/'author-sofa-reference/best_ckpt.pth'),('self',Path('../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth'))]:
    m=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    m.load_state_dict(torch.load(path,map_location='cuda'));codecs[name]=m
rows=[];stage_rows=[]
with torch.no_grad():
    for view in ['02','04','10','15','22']:
        raw=torch.from_numpy(np.load(data/'language_features'/(view+'_f.npy'))).float().cuda()
        seg=np.load(data/'language_features'/(view+'_s.npy'))[1:4].astype(np.int64)
        banks={'raw_CLIP':raw,**{name+'_codec':m.decode(m.encode(raw)) for name,m in codecs.items()}}
        all_scores={}
        for stage,values in banks.items():
            table=torch.stack([clip.get_relevancy(values,q)[:,0] for q in range(6)],1).cpu().numpy()
            all_scores[stage]=np.where(seg[:,None]>=0,np.moveaxis(table[seg],-1,1),0)
        for name in ['author','self']:
            base=root/('author-control/sofa-latents' if name=='author' else 'trained/sofa-latents')
            latent=np.stack([np.load(base/f'level_{level}'/(view+'.npy')) for level in [1,2,3]])
            all_scores[name+'_render']=score_latents(torch.from_numpy(latent).cuda(),codecs[name],clip,8192).cpu().numpy()
        for q,query in enumerate(queries):
            gt=np.asarray(Image.open(data/'segmentations'/view/(query+'.png')))[:,:,3]>0
            gt=cv2.resize(gt.astype(np.uint8),(1440,1080),interpolation=cv2.INTER_NEAREST)>0
            inner=cv2.erode(gt.astype(np.uint8),np.ones((15,15),np.uint8))>0
            outer=cv2.dilate(gt.astype(np.uint8),np.ones((15,15),np.uint8))>0
            for stage,scores in all_scores.items():
                masks=[calibrated_selection(scores[:,q][i:i+1])[1] for i in range(3)]
                level,pred,response=calibrated_selection(scores[:,q])
                def iou(mask):
                    return float(np.logical_and(mask,gt).sum()/np.logical_or(mask,gt).sum())
                row={'view':view,'query':query,'stage':stage,'chosen_level':level+1,'iou':iou(pred),
                    'level_iou_diagnostic_only':[iou(p) for p in masks],
                    'FP':int((pred&~gt).sum()),'FN':int((~pred&gt).sum()),
                    'deep_background_FP':int((pred&~outer).sum()),'interior_FN':int((~pred&inner).sum())}
                if stage.endswith('render'):
                    name=stage.split('_')[0];other='self' if name=='author' else 'author'
                    saved=np.asarray(Image.open(paths[name]/(view+'-q'+str(q)+'-prediction.png')))>0
                    assert np.array_equal(saved,pred)
                    other_level=lookup[other][(view,query)]['chosen_level']
                    row['iou_using_other_models_GT_free_level']=iou(masks[other_level-1])
                    row['other_models_level']=other_level
                    rows.append(row)
                stage_rows.append(row)
        print('Gap audit view',view,flush=True)
class_summary=[]
for query in queries:
    a=metrics['author']['per_class_iou'][query];s=metrics['self']['per_class_iou'][query]
    class_summary.append({'query':query,'author_iou':a,'self_iou':s,'self_minus_author_pp':100*(s-a),
        'contribution_to_overall_gap_pp':100*(s-a)/6})
stages={stage:float(np.mean([r['iou'] for r in stage_rows if r['stage']==stage])) for stage in all_scores}
report={'scope':'paired fixed-calibration diagnostic, no GT-tuned threshold/prompt/checkpoint; per-level IoUs are diagnostics only',
    'boundary_band':'fixed 7px dilation/erosion radius at 1440x1080',
    'class_summary':class_summary,'stage_mean_iou':stages,'paired_renders':rows,'all_stages':stage_rows}
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'classes':class_summary,'stages':stages},indent=2))

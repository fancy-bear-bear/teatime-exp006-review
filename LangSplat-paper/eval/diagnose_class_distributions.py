"""GT-conditioned score diagnostics, with fixed .4 threshold and GT-free selection."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import open_clip
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_iou_loc import OpenCLIPNetwork
from evaluate_streamed import score_latents
from evaluate_3dovs_original import select_level
from autoencoder.model import Autoencoder

root=Path('E:/langsplat-data/official');data=root/'preprocessed/sofa'
out=root/'author-control/class-distributions';out.mkdir(exist_ok=True)
torch.set_num_threads(1)
factory=open_clip.create_model_and_transforms
def local(*a,**kw):
    kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
    return factory(*a,**kw)
open_clip.create_model_and_transforms=local
try:clip=OpenCLIPNetwork('cuda')
finally:open_clip.create_model_and_transforms=factory
queries=(data/'segmentations/classes.txt').read_text().splitlines();clip.set_positives(queries)
models={}
for mode,path in [('author',root/'author-sofa-reference/best_ckpt.pth'),
                  ('self',Path('../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth'))]:
    m=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    m.load_state_dict(torch.load(path,map_location='cuda'));models[mode]=m
bins=np.linspace(0,1,201);rows=[];aggregates={}
def record(mode,view,query,level,score,gt,selected):
    positive=score[gt];negative=score[~gt];prediction=score>.4
    tp=int((prediction&gt).sum());fp=int((prediction&~gt).sum())
    fn=int((~prediction&gt).sum());tn=int((~prediction&~gt).sum())
    r={'mode':mode,'view':view,'query':query,'level':level,'selected_without_GT':selected,
       'foreground_pixels':len(positive),'background_pixels':len(negative),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
       'recall':tp/(tp+fn) if tp+fn else 0,'false_positive_rate':fp/(fp+tn) if fp+tn else 0,
       'precision':tp/(tp+fp) if tp+fp else 0,'iou':tp/(tp+fp+fn) if tp+fp+fn else 1}
    for region,values in [('foreground',positive),('background',negative)]:
        r[region+'_mean']=float(values.mean()) if len(values) else None
        r[region+'_quantiles_05_25_50_75_95']=np.quantile(values,[.05,.25,.5,.75,.95]).tolist() if len(values) else []
    rows.append(r)
    if selected:
        key=(mode,query)
        if key not in aggregates:aggregates[key]={'fg_hist':np.zeros(200,dtype=np.int64),'bg_hist':np.zeros(200,dtype=np.int64),'rows':[]}
        a=aggregates[key];a['fg_hist']+=np.histogram(positive,bins)[0];a['bg_hist']+=np.histogram(negative,bins)[0];a['rows'].append(r)

with torch.no_grad():
    for folder in sorted(p for p in (data/'segmentations').iterdir() if p.is_dir()):
        view=folder.name
        raw=torch.from_numpy(np.load(data/'language_features'/(view+'_f.npy'))).float().cuda()
        seg=np.load(data/'language_features'/(view+'_s.npy'))[1:4].astype(np.int64)
        table=torch.stack([clip.get_relevancy(raw,q)[:,0] for q in range(len(queries))],1).cpu().numpy()
        raw_scores=np.moveaxis(table[seg],-1,1)
        raw_scores=np.where(seg[:,None]>=0,raw_scores,0)
        for mode in ['raw_CLIP','author','self']:
            if mode=='raw_CLIP':scores=raw_scores
            else:
                base=root/('author-control/sofa-latents' if mode=='author' else 'trained/sofa-latents')
                latent=np.stack([np.load(base/f'level_{level}'/(view+'.npy')) for level in (1,2,3)])
                scores=score_latents(torch.from_numpy(latent).cuda(),models[mode],clip,8192).cpu().numpy()
            for q,query in enumerate(queries):
                gt=np.asarray(Image.open(folder/(query+'.png')))[:,:,3]>0
                h,w=scores.shape[-2:];gt=cv2.resize(gt.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
                chosen,_,_=select_level(scores[:,q])
                for level in range(3):record(mode,view,query,level+1,scores[level,q],gt,level==chosen)
        print('Distribution diagnostic view',view,flush=True)
summary=[]
for (mode,query),a in aggregates.items():
    rr=a['rows'];counts={k:sum(r[k] for r in rr) for k in ['TP','FP','FN','TN','foreground_pixels','background_pixels']}
    summary.append({'mode':mode,'query':query,**counts,
        'mean_view_IoU':float(np.mean([r['iou'] for r in rr])),
        'foreground_mean':sum(r['foreground_mean']*r['foreground_pixels'] for r in rr)/counts['foreground_pixels'],
        'background_mean':sum(r['background_mean']*r['background_pixels'] for r in rr)/counts['background_pixels'],
        'recall':counts['TP']/(counts['TP']+counts['FN']),
        'false_positive_rate':counts['FP']/(counts['FP']+counts['TN']),
        'selected_levels':[r['level'] for r in rr],
        'foreground_histogram':a['fg_hist'].tolist(),'background_histogram':a['bg_hist'].tolist()})
for q,query in enumerate(queries):
    fig,axes=plt.subplots(1,3,figsize=(14,3.5),sharex=True)
    for ax,mode in zip(axes,['raw_CLIP','author','self']):
        a=aggregates[(mode,query)];centers=(bins[:-1]+bins[1:])/2
        for key,label,color in [('fg_hist','Object','tab:blue'),('bg_hist','Background','tab:orange')]:
            hist=a[key];ax.plot(centers,hist/max(hist.sum(),1)/.005,label=label,color=color)
        ax.axvline(.4,color='black',linestyle='--',label='Fixed threshold .4');ax.set_title(mode);ax.set_xlabel('Relevancy');ax.grid(alpha=.2)
    axes[0].set_ylabel('Density within region');axes[-1].legend(fontsize=8)
    fig.suptitle(query+' — five views, predicted-mask level selection');fig.tight_layout()
    fig.savefig(out/f'class-{q}.png',dpi=160);plt.close(fig)
report={'scope':'GT-conditioned diagnostic only; no threshold/query/model tuning',
    'threshold':.4,'aggregation':'pixel-weighted distributions; mean view IoU; level selected without GT',
    'histogram_edges':bins.tolist(),'summary':summary,'per_view_per_level':rows}
(out/'report.json').write_text(json.dumps(report,indent=2))
with (out/'summary.csv').open('w',newline='') as f:
    keys=[k for k in summary[0] if 'histogram' not in k];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summary)
print('Saved',out,flush=True)

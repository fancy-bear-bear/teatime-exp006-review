"""Implement the published supplementary 3D-OVS mask-selection procedure.

The repository releases a LERF evaluator, not a 3D-OVS evaluator. This adapter
therefore states the paper rule explicitly: raw relevance threshold .4, choose
the level with highest mean response inside its predicted mask; no GT selection,
per-query min/max normalization or LERF smoothing is applied.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from evaluate_streamed import score_latents
from evaluate_iou_loc import OpenCLIPNetwork
from autoencoder.model import Autoencoder


def select_level(scores,threshold=.4):
    masks=scores>threshold
    areas=masks.sum(axis=(1,2))
    responses=np.divide((scores*masks).sum(axis=(1,2)),areas,
                        out=np.zeros(len(scores),np.float64),where=areas>0)
    chosen=int(responses.argmax())
    return chosen,masks[chosen],responses


def calibrated_selection(scores,threshold=.4):
    """Separate V2-inspired diagnostic profile, never the V1 reference metric."""
    smoothed=np.stack([.5*(s+cv2.blur(s,(29,29),borderType=cv2.BORDER_REFLECT)) for s in scores])
    low=smoothed.min(axis=(1,2),keepdims=True)
    high=smoothed.max(axis=(1,2),keepdims=True)
    calibrated=np.clip(2*(smoothed-low)/(high-low+1e-9)-1,0,1)
    masks=np.stack([cv2.blur((s>threshold).astype(np.float32),(7,7),borderType=cv2.BORDER_REFLECT)>.5 for s in calibrated])
    areas=masks.sum(axis=(1,2))
    confidence=np.divide((smoothed*masks).sum(axis=(1,2)),areas,
                         out=np.zeros(len(scores),np.float64),where=areas>0)
    chosen=int(confidence.argmax())
    return chosen,masks[chosen],confidence


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--features',required=True);parser.add_argument('--annotations',required=True)
    parser.add_argument('--ae_checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--scope',choices=['self-trained','author-control'],default='self-trained')
    parser.add_argument('--profile',choices=['v1-supplement','calibrated-diagnostic'],default='v1-supplement')
    args=parser.parse_args();torch.set_num_threads(1)
    annotations=Path(args.annotations);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    queries=[line.strip() for line in (annotations/'classes.txt').read_text().splitlines() if line.strip()]
    factory=open_clip.create_model_and_transforms
    def local_weights(*a,**kw):
        kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
        return factory(*a,**kw)
    open_clip.create_model_and_transforms=local_weights
    try:clip=OpenCLIPNetwork('cuda')
    finally:open_clip.create_model_and_transforms=factory
    clip.set_positives(queries)
    ae=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    ae.load_state_dict(torch.load(args.ae_checkpoint,map_location='cuda'))
    rows=[]
    with torch.no_grad():
        for folder in sorted(p for p in annotations.iterdir() if p.is_dir()):
            latent=np.stack([np.load(Path(args.features)/f'level_{i}'/(folder.name+'.npy')) for i in (1,2,3)])
            scores=score_latents(torch.from_numpy(latent).cuda(),ae,clip,8192).cpu().numpy()
            for q,query in enumerate(queries):
                selector=select_level if args.profile=='v1-supplement' else calibrated_selection
                level,prediction,responses=selector(scores[:,q])
                image=Image.open(folder/(query+'.png'))
                raw=np.asarray(image)
                gt=raw[:,:,3]>0 if raw.ndim==3 and raw.shape[2]==4 else (raw>0).any(-1) if raw.ndim==3 else raw>0
                h,w=prediction.shape
                if gt.shape!=(h,w):gt=cv2.resize(gt.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
                intersection=int(np.logical_and(gt,prediction).sum());union=int(np.logical_or(gt,prediction).sum())
                iou=intersection/union if union else 1.
                rows.append({'view':folder.name,'query':query,'iou':iou,'chosen_level':level+1,
                             'predicted_mask_mean_responses':responses.tolist(),'intersection':intersection,'union':union})
                Image.fromarray(prediction.astype(np.uint8)*255).save(out/(folder.name+'-q'+str(q)+'-prediction.png'))
            print('Evaluated view',folder.name,flush=True)
    per_class={query:float(np.mean([r['iou'] for r in rows if r['query']==query])) for query in queries}
    result={'scope':('independently retrained AE and language fields using author-preprocessed SAM/CLIP and RGB initialization'
                     if args.scope=='self-trained' else 'author model evaluation control; not our training'),
            'protocol':('published supplementary 3D-OVS threshold .4 / predicted-mask mean response level selection'
                        if args.profile=='v1-supplement' else 'ALTERNATIVE V2-inspired calibration diagnostic: 29px half-blend, per-map minmax/2x-1, .4 threshold, 7px majority, predicted mean selection; NOT V1 reproduction'),
            'profile':args.profile,
            'implementation':'independent evaluator adapter; original upstream CLIP relevancy and AE decoder',
            'ground_truth_resize':'nearest-neighbor from supplied 4096x3072 masks to official default 1440x1080 render size',
            'training_view_overlap':'annotated views are included in original per-scene training; GT masks were not training inputs',
            'mean_iou':float(np.mean(list(per_class.values()))),'per_class_iou':per_class,
            'query_view_pairs':len(rows),'paper_sofa_mean_iou':.90,'rows':rows}
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()

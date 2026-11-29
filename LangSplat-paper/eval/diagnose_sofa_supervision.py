"""Audit fixed SAM/CLIP supervision and codecs, without fitting to GT scores."""
import json
from pathlib import Path
import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from evaluate_3dovs_original import select_level
from evaluate_iou_loc import OpenCLIPNetwork
from autoencoder.model import Autoencoder


def main():
    torch.set_num_threads(1)
    root=Path('E:/langsplat-data/official/preprocessed/sofa')
    annotations=root/'segmentations'
    queries=(annotations/'classes.txt').read_text().splitlines()
    original=open_clip.create_model_and_transforms
    def local(*a,**kw):
        kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
        return original(*a,**kw)
    open_clip.create_model_and_transforms=local
    try:clip=OpenCLIPNetwork('cuda')
    finally:open_clip.create_model_and_transforms=original
    clip.set_positives(queries)
    codecs={}
    for name,path in [('author','E:/langsplat-data/official/author-sofa-reference/best_ckpt.pth'),
                      ('retrained','../autoencoder/ckpt/sofa-original-retrain/best_ckpt.pth')]:
        ae=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
        ae.load_state_dict(torch.load(path,map_location='cuda'))
        codecs[name]=ae
    rows=[];encoding=[]
    with torch.no_grad():
        for folder in sorted(p for p in annotations.iterdir() if p.is_dir()):
            f=torch.from_numpy(np.load(root/'language_features'/(folder.name+'_f.npy'))).float().cuda()
            supplied=torch.from_numpy(np.load(root/'language_features_dim3'/(folder.name+'_f.npy'))).float().cuda()
            own=torch.from_numpy(np.load(root/'language_features_dim3_retrained'/(folder.name+'_f.npy'))).float().cuda()
            seg=np.load(root/'language_features'/(folder.name+'_s.npy')).astype(np.int64)[1:4]
            features={'raw_CLIP_supervision':f}
            for name,ae in codecs.items():
                encoded=ae.encode(f)
                features[name+'_encode_decode']=ae.decode(encoded)
                encoding.append({'view':folder.name,'codec':name,
                    'cosine_to_supplied_latent':float(torch.nn.functional.cosine_similarity(encoded,supplied).mean()),
                    'max_abs_to_own_stored_latent':float((encoded-own).abs().max()) if name=='retrained' else None,
                    'supplied_decode_cosine_to_raw':float(torch.nn.functional.cosine_similarity(ae.decode(supplied),f).mean()),
                    'raw_feature_norm_mean':float(f.norm(dim=-1).mean()),
                    'supplied_latent_norm_mean':float(supplied.norm(dim=-1).mean()),
                    'reconstruction_cosine':float(torch.nn.functional.cosine_similarity(features[name+'_encode_decode'],f).mean())})
            features['supplied_latent_author_decode']=codecs['author'].decode(supplied)
            for mode,values in features.items():
                table=torch.stack([clip.get_relevancy(values,q)[:,0] for q in range(len(queries))],1).cpu().numpy()
                for q,query in enumerate(queries):
                    scores=table[:,q][seg]
                    scores=np.where(seg>=0,scores,0)
                    level,prediction,response=select_level(scores)
                    raw=np.asarray(Image.open(folder/(query+'.png')))
                    gt=raw[:,:,3]>0
                    h,w=prediction.shape
                    gt=cv2.resize(gt.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
                    union=np.logical_or(gt,prediction).sum()
                    rows.append({'view':folder.name,'mode':mode,'query':query,
                                 'iou':float(np.logical_and(gt,prediction).sum()/union) if union else 1.,
                                 'chosen_level':level+1})
            print('Supervision diagnostic',folder.name,flush=True)
    means={mode:float(np.mean([r['iou'] for r in rows if r['mode']==mode])) for mode in features}
    report={'scope':'fixed supervision/codec diagnostic; not trained Gaussian segmentation results',
            'protocol':'same .4 threshold and predicted-mask mean selection; no GT tuning',
            'mean_iou_by_mode':means,'encoding':encoding,'rows':rows}
    out=Path('E:/langsplat-data/official/author-control/sofa-supervision-diagnostic.json')
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps(means,indent=2))


if __name__=='__main__':main()

"""Call original LERF metric functions with memory-batched decoding only."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import open_clip
import evaluate_iou_loc as official
from autoencoder.model import Autoencoder


def exact_fast_smooth(mask):
    h,w=mask.shape;y=np.arange(h);x=np.arange(w)
    y0=np.maximum(0,y-3);y1=np.minimum(y+4,h-1)
    x0=np.maximum(0,x-3);x1=np.minimum(x+4,w-1)
    integral=cv2.integral(mask.astype(np.uint8))
    count=(integral[y1[:,None],x1]-integral[y0[:,None],x1]
           -integral[y1[:,None],x0]+integral[y0[:,None],x0])
    return (count*2>(y1-y0)[:,None]*(x1-x0)).astype(np.uint8)


def score_latents(latent,decoder,clip,chunk_size):
    levels,h,w,_=latent.shape;result=[]
    for level in range(levels):
        scores=[[] for _ in clip.positives]
        for chunk in latent[level].reshape(-1,3).split(chunk_size):
            decoded=decoder.decode(chunk)
            for q in range(len(scores)):scores[q].append(clip.get_relevancy(decoded,q)[:,0])
        result.append(torch.stack([torch.cat(values).reshape(h,w) for values in scores]))
    return torch.stack(result)


def configure_published_mean_filter(size):
    if size==30:return
    if size!=20:raise ValueError('Only the released-code 30px or supplement 20px profile is defined')
    class ChangeMeanFilter(ast.NodeTransformer):
        def __init__(self):self.changed=0
        def visit_Assign(self,node):
            if (len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
                and node.targets[0].id=='scale' and isinstance(node.value,ast.Constant)
                and node.value.value==30):
                node.value=ast.copy_location(ast.Constant(value=20),node.value);self.changed+=1
            return node
    for name in ('activate_stream','lerf_localization'):
        tree=ast.parse(inspect.getsource(getattr(official,name)))
        transformer=ChangeMeanFilter();tree=transformer.visit(tree)
        if transformer.changed!=1:raise ValueError('Official source changed; do not patch ambiguous code')
        # Compile the trusted pinned function after changing only the declared
        # mean-filter constant; keep every other metric operation unchanged.
        exec(compile(ast.fix_missing_locations(tree),'<published-supplement-20px>', 'exec'),official.__dict__)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--features',required=True);parser.add_argument('--annotations',required=True)
    parser.add_argument('--ae_checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--clip_weights',default='E:/langsplat-data/models/open_clip_pytorch_model.bin')
    parser.add_argument('--chunk_size',type=int,default=8192)
    parser.add_argument('--mean_filter_size',type=int,choices=[20,30],default=30)
    parser.add_argument('--scope',choices=['author-control','self-trained'],default='author-control')
    args=parser.parse_args();torch.set_num_threads(1)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    factory=open_clip.create_model_and_transforms
    def local_model(*a,**kw):kw['pretrained']=args.clip_weights;return factory(*a,**kw)
    open_clip.create_model_and_transforms=local_model
    try:clip=official.OpenCLIPNetwork('cuda')
    finally:open_clip.create_model_and_transforms=factory
    ae=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
    ae.load_state_dict(torch.load(args.ae_checkpoint,map_location='cuda'))
    annotations,shape,image_paths=official.eval_gt_lerfdata(Path(args.annotations),out)
    colormap=official.colormaps.ColormapOptions(colormap='turbo',normalize=True,colormap_min=-1.,colormap_max=1.)
    official.smooth=exact_fast_smooth
    configure_published_mean_filter(args.mean_filter_size)
    rows=[];correct=0;total=0
    with torch.no_grad():
        for j,(index,labels) in enumerate(annotations.items()):
            latent=np.stack([np.load(Path(args.features)/f'level_{level}'/f'{int(index):05d}.npy') for level in (1,2,3)])
            if latent.shape[1:3]!=shape:raise ValueError('Render/annotation resolution mismatch')
            clip.set_positives(list(labels.keys()))
            maps=score_latents(torch.from_numpy(latent).cuda(),ae,clip,args.chunk_size)
            if not torch.isfinite(maps).all():raise ValueError('Non-finite relevance scores')
            # Original activate_stream mutates maps. Each metric must get a fresh
            # clone of the raw scores, as independent original forward calls do.
            clip.get_max_across=lambda _latent:maps.clone()
            image=cv2.imread(image_paths[j])[...,::-1].copy()/255.
            image=torch.from_numpy(image.astype(np.float32)).cuda()
            folder=out/f'{int(index)+1:05d}';folder.mkdir(exist_ok=True)
            ious,levels=official.activate_stream(None,image,clip,folder,labels,.4,colormap)
            correct+=official.lerf_localization(None,image,clip,folder,labels)
            total+=len(labels)
            for query,iou,level in zip(labels,ious,levels):
                rows.append({'frame':int(index)+1,'query':query,'iou':float(iou),'chosen_level':int(level)+1})
            print('Evaluated frame',int(index)+1,flush=True)
    record={'scope':('author model evaluation control, not independently trained results'
                     if args.scope=='author-control' else 'independently retrained native-scene AE and language fields, independently trained RGB initialization'),
            'protocol':'original metric functions; threshold .4; '+str(args.mean_filter_size)+'px mean filter',
            'mean_filter_size':args.mean_filter_size,
            'profile_source':'released code' if args.mean_filter_size==30 else 'supplement: only the two mean-filter constants changed from 30 to 20',
            'decoder_batch':args.chunk_size,'mask_smooth':'bit-exact vectorization of original clipped neighborhoods',
            'ae_checkpoint':args.ae_checkpoint,'mean_iou':sum(r['iou'] for r in rows)/len(rows),
            'localization_accuracy':correct/total,'query_view_pairs':total,'rows':rows}
    (out/'metrics.json').write_text(json.dumps(record,indent=2))
    print(json.dumps({k:v for k,v in record.items() if k!='rows'},indent=2))


if __name__=='__main__':main()

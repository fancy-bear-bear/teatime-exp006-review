"""Render independently retrained language levels using native/default size."""
import gc
import json
from pathlib import Path
import argparse
import numpy as np
import torch
from arguments import ModelParams,PipelineParams
from scene import Scene,GaussianModel
from gaussian_renderer import render


def main():
    parser=argparse.ArgumentParser();mp=ModelParams(parser);pp=PipelineParams(parser)
    parser.add_argument('--checkpoints',required=True)
    parser.add_argument('--scope',choices=['self-trained','author-control'],default='self-trained')
    args=parser.parse_args();args.include_feature=True;args.data_device='cpu';args.eval=False;args.resolution=-1
    args.language_features_name='language_features_dim3_retrained'
    root=Path(args.source_path);out=Path(args.model_path);out.mkdir(parents=True,exist_ok=True)
    names=sorted(p.name for p in (root/'segmentations').iterdir() if p.is_dir())
    metadata=[]
    with torch.no_grad():
        for level in (1,2,3):
            args.feature_level=level
            g=GaussianModel(3);scene=Scene(mp.extract(args),g,shuffle=False)
            views={v.image_name:v for v in scene.getTrainCameras()}
            path=Path(args.checkpoints)/f'sofa_{level}'/'chkpnt30000.pth'
            params,step=torch.load(path,map_location='cpu')
            if len(params)!=13 or step!=30000:raise ValueError('Incomplete original-budget language model')
            transferred=tuple(p.detach().cuda() if torch.is_tensor(p) else p for p in params)
            g.restore(transferred,args,mode='test')
            folder=out/f'level_{level}';folder.mkdir(exist_ok=True)
            for name in names:
                view=views[name]
                output=render(view,g,pp.extract(args),torch.zeros(3,device='cuda'),args)
                latent=output['language_feature_image'].permute(1,2,0).cpu().numpy()
                if not np.isfinite(latent).all():raise ValueError('Non-finite rendered features')
                np.save(folder/(name+'.npy'),latent)
                metadata.append({'level':level,'image_name':name,'shape':list(latent.shape)})
            del scene,g,views,view,output,params,transferred
            gc.collect();torch.cuda.empty_cache()
    (out/'render-metadata.json').write_text(json.dumps({'scope':args.scope,
        'resolution':'official default -1; input height capped at 1080 by upstream loader','renders':metadata},indent=2))


if __name__=='__main__':main()

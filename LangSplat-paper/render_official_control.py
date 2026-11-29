"""Render annotated views from author checkpoints at native/default resolution.

This is an evaluation control, not a claim of independent model training.
Original geometry/rendering code is used; checkpoint optimizer tensors stay on
CPU because evaluation does not consume them.
"""
import argparse
import gc
import json
from pathlib import Path
import torch
import numpy as np
from arguments import ModelParams,PipelineParams
from scene import Scene,GaussianModel
from gaussian_renderer import render


def main():
    parser=argparse.ArgumentParser()
    mp=ModelParams(parser);pp=PipelineParams(parser)
    parser.add_argument('--checkpoint_root',required=True)
    parser.add_argument('--annotations',required=True)
    parser.add_argument('--scope',choices=['author-control','self-trained'],default='author-control')
    args=parser.parse_args();args.include_feature=True
    args.data_device='cpu';args.eval=False;args.resolution=-1
    out=Path(args.model_path);out.mkdir(parents=True,exist_ok=True)
    names=[p.stem for p in sorted(Path(args.annotations).glob('frame_*.json'))]
    mapping=[]
    with torch.no_grad():
        for level in (1,2,3):
            args.feature_level=level
            g=GaussianModel(args.sh_degree);scene=Scene(mp.extract(args),g,shuffle=False)
            views=scene.getTrainCameras()
            path=Path(args.checkpoint_root)/f'teatime_{level}'/'chkpnt30000.pth'
            params,step=torch.load(path,map_location='cpu')
            if len(params)!=13 or step!=30000:raise ValueError('Not an author language checkpoint at step 30000')
            device_params=tuple(value.detach().cuda() if torch.is_tensor(value) else value for value in params)
            g.restore(device_params,args,mode='test')
            folder=out/f'level_{level}';folder.mkdir(exist_ok=True)
            for name in names:
                index=int(name.split('_')[-1])-1;view=views[index]
                if view.image_name!=name:raise ValueError('Original ordinal mapping differs from annotation name')
                result=render(view,g,pp.extract(args),torch.zeros(3,device='cuda'),args)
                latent=result['language_feature_image'].permute(1,2,0).cpu().numpy()
                if not np.isfinite(latent).all():raise ValueError('Non-finite latent render')
                np.save(folder/f'{index:05d}.npy',latent)
                mapping.append({'level':level,'ordinal':index,'image_name':name,'shape':list(latent.shape)})
                print(level,name,latent.shape,flush=True)
            del params,device_params,result,g,scene,views,view
            gc.collect();torch.cuda.empty_cache()
    (out/'render-control.json').write_text(json.dumps({'scope':args.scope,
        'checkpoint_root':args.checkpoint_root,'mapping':mapping,'input_view_count':177,
        'resolution':-1,'data_storage':'CPU; does not change rendering resolution or math'},indent=2))


if __name__=='__main__':main()

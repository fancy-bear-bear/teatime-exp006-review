"""Audit resources, frozen geometry, view identity and rendered feature integrity."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import torch
from arguments import ModelParams,PipelineParams
from scene import Scene,GaussianModel
from gaussian_renderer import render


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def main():
    torch.set_num_threads(1)
    source=Path('E:/langsplat-data/official/preprocessed/sofa')
    reference=Path('E:/langsplat-data/official/author-sofa-reference')
    out=Path('E:/langsplat-data/official/author-control/chain-audit');out.mkdir(exist_ok=True)
    provenance=json.loads((reference/'provenance.json').read_text())
    files=[{'name':r['name'],'sha256_matches_download':sha(reference/r['name'])==r['sha256']}
           for r in provenance['records']]
    with zipfile.ZipFile(reference/'ae.zip') as z:
        item=next(i for i in z.infolist() if i.filename.endswith('best_ckpt.pth'))
        ae_matches=z.read(item)==(reference/'best_ckpt.pth').read_bytes()
    rgb,_=torch.load(source/'sofa/chkpnt30000.pth',map_location='cpu')
    report={'resource_files':files,'AE_matches_author_zip_bytes':ae_matches,
            'scope':'author control chain audit; no hyperparameter or query tuning','models':[]}
    parser=argparse.ArgumentParser();mp=ModelParams(parser);pp=PipelineParams(parser)
    args=parser.parse_args(['-s',str(source),'-m',str(out),'--data_device','cpu'])
    args.include_feature=True;args.language_features_name='language_features_dim3';args.feature_level=1
    g=GaussianModel(3);scene=Scene(mp.extract(args),g,shuffle=False)
    cameras={v.image_name:v for v in scene.getTrainCameras()}
    names=sorted(p.name for p in (source/'segmentations').iterdir() if p.is_dir())
    images={name:cameras[name].original_image.numpy().transpose(1,2,0) for name in names}
    latent_stats=[];rgb_results=[];metric_checks=[]
    for level in (1,2,3):
        params,step=torch.load(reference/f'sofa_{level}'/'chkpnt30000.pth',map_location='cpu')
        equality={str(i):torch.equal(params[i],rgb[i]) for i in range(1,7)}
        report['models'].append({'level':level,'step':step,'points':len(params[1]),
                                 'RGB_fields_equal_supplied_init':equality,
                                 'language_finite':bool(torch.isfinite(params[7]).all())})
        moved=tuple(p.detach().cuda() if torch.is_tensor(p) else p for p in params)
        g.restore(moved,args,mode='test')
        with torch.no_grad():
            for name in names:
                output=render(cameras[name],g,pp.extract(args),torch.zeros(3,device='cuda'),args)
                latent=output['language_feature_image'].permute(1,2,0).cpu().numpy()
                saved=np.load(out.parent/'sofa-latents'/f'level_{level}'/(name+'.npy'))
                latent_stats.append({'level':level,'view':name,'shape':list(latent.shape),
                    'finite':bool(np.isfinite(latent).all()),'std':float(latent.std()),
                    'max_abs_difference_to_evaluated_render':float(np.max(np.abs(saved-latent)))})
                if level==1:
                    pred=output['render'].clamp(0,1).permute(1,2,0).cpu().numpy()
                    errors={other:float(np.mean((pred-im)**2)) for other,im in images.items()}
                    rgb_results.append({'view':name,'mse_against_views':errors,
                        'best_matching_view':min(errors,key=errors.get),'own_view_PSNR':float(-10*np.log10(errors[name]))})
                    Image.fromarray((pred*255).astype(np.uint8)).save(out/(name+'-RGB.png'))
                    Image.fromarray((images[name]*255).astype(np.uint8)).save(out/(name+'-input.png'))
        del params,moved;gc.collect();torch.cuda.empty_cache()
    for folder in sorted(p for p in (source/'segmentations').iterdir() if p.is_dir()):
        for p in folder.glob('*.png'):
            im=np.asarray(Image.open(p));alpha=im[:,:,3]>0;red=im[:,:,0]>0
            metric_checks.append({'view':folder.name,'query':p.stem,
                'alpha_equals_RGB_foreground':bool(np.array_equal(alpha,red)),
                'foreground_fraction':float(alpha.mean()),'binary_values':np.unique(im).tolist()})
    def iou(a,b):return int(np.logical_and(a,b).sum())/int(np.logical_or(a,b).sum())
    a=np.array([1,1,0,0],dtype=bool);b=np.array([1,0,1,0],dtype=bool)
    report.update({'renders':latent_stats,'RGB_view_checks':rgb_results,'GT_checks':metric_checks,
        'metric_unit_checks':{'identical_mask':iou(a,a),'disjoint_mask':iou(a,~a),'known_one_third':iou(a,b)}})
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('renders','GT_checks','resource_files')},indent=2))


if __name__=='__main__':main()

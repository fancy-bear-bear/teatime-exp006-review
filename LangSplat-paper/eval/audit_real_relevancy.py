"""Real author weights/text/features: compare streamed scores to upstream."""
import json
from pathlib import Path
import numpy as np
import open_clip
import torch
from evaluate_iou_loc import OpenCLIPNetwork
from evaluate_streamed import score_latents
from autoencoder.model import Autoencoder

torch.set_num_threads(1)
root=Path('E:/langsplat-data/official')
factory=open_clip.create_model_and_transforms
def local(*a,**kw):
    kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
    return factory(*a,**kw)
open_clip.create_model_and_transforms=local
try:clip=OpenCLIPNetwork('cuda')
finally:open_clip.create_model_and_transforms=factory
queries=(root/'preprocessed/sofa/segmentations/classes.txt').read_text().splitlines()
clip.set_positives(queries)
ae=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda().eval()
ae.load_state_dict(torch.load(root/'author-sofa-reference/best_ckpt.pth',map_location='cuda'))
results=[]
with torch.no_grad():
    for name in ['02','04','10','15','22']:
        # Fixed grid of actual rendered pixels, independent of GT.
        latent=np.stack([np.load(root/f'author-control/sofa-latents/level_{level}/{name}.npy')[::100,::100]
                         for level in (1,2,3)])
        x=torch.from_numpy(latent).cuda();l,h,w,_=x.shape
        expected=clip.get_max_across(ae.decode(x.reshape(-1,3)).reshape(l,h,w,512))
        actual=score_latents(x,ae,clip,13)
        difference=float((expected-actual).abs().max())
        assert torch.allclose(expected,actual,atol=1e-6,rtol=1e-6)
        results.append({'view':name,'max_abs_score_difference':difference,
                        'same_threshold_masks':bool(torch.equal(expected>.4,actual>.4))})
out=root/'author-control/chain-audit/real-relevancy-equivalence.json'
out.write_text(json.dumps({'queries':queries,'results':results,
    'scope':'real author codec and model features; grid sampled without GT'},indent=2))
print(json.dumps(results,indent=2))

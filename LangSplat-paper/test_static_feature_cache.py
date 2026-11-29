"""Compare cached targets element-for-element with native real-scene loading."""
import argparse
import json
from pathlib import Path
import torch
from arguments import ModelParams
from scene import Scene,GaussianModel
from static_feature_cache import install_target_cache

parser=argparse.ArgumentParser();mp=ModelParams(parser)
args=parser.parse_args(['-s','E:/langsplat-data/official/preprocessed/sofa',
    '-m','E:/langsplat-data/official/cache-test','--data_device','cpu',
    '--language_features_name','language_features_dim3_retrained','--feature_level','1'])
Path(args.model_path).mkdir(parents=True,exist_ok=True)
scene=Scene(mp.extract(args),GaussianModel(3),shuffle=False)
original,entries=install_target_cache();reports=[]
for camera in scene.getTrainCameras()[:2]:
    cached=camera.get_language_feature('E:/langsplat-data/official/preprocessed/sofa/language_features_dim3_retrained',1)
    fresh=original(camera,'E:/langsplat-data/official/preprocessed/sofa/language_features_dim3_retrained',1)
    again=camera.get_language_feature('E:/langsplat-data/official/preprocessed/sofa/language_features_dim3_retrained',1)
    assert all(torch.equal(a,b) for a,b in zip(cached,fresh))
    assert all(a.data_ptr()==b.data_ptr() for a,b in zip(cached,again))
    reports.append({'view':camera.image_name,'shape':list(cached[0].shape),'bit_exact':True})
Path('E:/langsplat-setup/official-reference/static-cache-verification.json').write_text(json.dumps(reports,indent=2))
print('PASS: actual native targets and masks are bit-exact; repeat calls reuse immutable tensors')

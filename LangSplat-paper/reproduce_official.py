"""Invoke the pinned official optimizer with its training defaults.

The stage flag selects RGB pretraining or frozen-geometry language training.
No camera subset, resolution reduction, point cap or altered loss is introduced.
The installed CUDA extensions are from the pinned official submodules.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import subprocess
import diff_gaussian_rasterization
import torch
from PIL import Image
from arguments import ModelParams, OptimizationParams, PipelineParams
from train import training
from utils.general_utils import safe_state


def main():
    parser=argparse.ArgumentParser()
    model=ModelParams(parser); optimizer=OptimizationParams(parser); pipeline=PipelineParams(parser)
    parser.add_argument('--stage',choices=['rgb','language'],required=True)
    parser.add_argument('--start_checkpoint',default=None)
    parser.add_argument('--cache_language_targets',action='store_true')
    args=parser.parse_args()
    args.include_feature=args.stage=='language'
    for name,value in vars(optimizer.extract(args)).items():
        if name=='include_feature':continue
        if value!=parser.get_default(name):
            parser.error('Original optimizer default was overridden: '+name)
    if args.sh_degree!=3 or args.white_background:
        parser.error('This original-config reproduction uses SH degree 3 and black background')
    if args.stage=='language' and (not args.start_checkpoint or args.feature_level not in (1,2,3)):
        parser.error('Language training needs the RGB checkpoint and feature level 1/2/3')
    if args.eval or args.resolution!=-1 or args.iterations!=30000:
        parser.error('Original-config entry requires all input views, native/default resolution and 30000 steps')
    safe_state(False)
    if args.cache_language_targets:
        if args.stage!='language':raise ValueError('Target cache applies only to immutable language inputs')
        from static_feature_cache import install_target_cache
        install_target_cache()
    out=Path(args.model_path);out.mkdir(parents=True,exist_ok=True)
    images=sorted((Path(args.source_path)/args.images).glob('*.jpg'))
    if not images:raise ValueError('No input images')
    shapes=sorted({Image.open(p).size for p in images})
    source=Path(__file__).resolve().parent
    record={'status':'running','stage':args.stage,'upstream_commit':'d70edb86df0fcbda19dc0d9739a3e5140a5e65fc',
            'optimizer_defaults_verified':True,
            'config':vars(args),'input_views':len(images),'input_shapes_wh':shapes,
            'image_names':[p.stem for p in images],
            'source_hashes':{name:hashlib.sha256((source/name).read_bytes()).hexdigest()
                for name in ['train.py','arguments/__init__.py','scene/gaussian_model.py','gaussian_renderer/__init__.py']},
            'rasterizer_commit':subprocess.check_output(['git','-C',str(source/'submodules/langsplat-rasterization'),'rev-parse','HEAD'],text=True).strip(),
            'cuda_extension':diff_gaussian_rasterization._C.__file__,
            'cuda_extension_sha256':hashlib.sha256(Path(diff_gaussian_rasterization._C.__file__).read_bytes()).hexdigest(),
            'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0)},
            'runtime_caveat':'Windows/Python3.8/Torch2.4 CUDA11.8 compatibility environment differs from upstream environment.yml'}
    def save(): (out/'reproduction-status.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    save(); torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
    print(json.dumps(record,indent=2),flush=True)
    try:
        training(model.extract(args),optimizer.extract(args),pipeline.extract(args),
                 [7000,30000],[7000,30000],[5000,10000,15000,20000,25000,30000],args.start_checkpoint,-1)
        torch.cuda.synchronize()
        record['status']='completed'
    except Exception as error:
        record['status']='failed';record['error_type']=type(error).__name__;record['error']=str(error)
        tb=error.__traceback__
        while tb:
            gaussian=tb.tb_frame.f_locals.get('gaussians')
            if gaussian is not None:
                record['gaussian_count_at_failure']=len(gaussian.get_xyz)
                record['iteration_at_failure']=tb.tb_frame.f_locals.get('iteration')
            tb=tb.tb_next
        record['traceback']=traceback.format_exc()
        raise
    finally:
        record['elapsed_seconds']=time.perf_counter()-started
        record['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/1024**2
        save()


if __name__=='__main__':main()

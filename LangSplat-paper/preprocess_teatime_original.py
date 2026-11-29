"""Full-view native-size preprocessing with original SAM settings and resumable IO."""
import json
from pathlib import Path
import time
import ctypes
import cv2
import numpy as np
import open_clip
import torch
import preprocess as original
from exact_mask_nms import mask_nms

source=Path('E:/langsplat-data/lerf_ovs/teatime')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
out=source/'language_features';out.mkdir(exist_ok=True)
status=Path('E:/langsplat-data/official/teatime-preprocess-status.json')
original.seed_everything(42)
factory=open_clip.create_model_and_transforms
def local(*a,**kw):
    kw['pretrained']='E:/langsplat-data/models/open_clip_pytorch_model.bin'
    return factory(*a,**kw)
open_clip.create_model_and_transforms=local
try:original.model=original.OpenCLIPNetwork(original.OpenCLIPNetworkConfig)
finally:open_clip.create_model_and_transforms=factory
# Independent mask embeddings in eval mode; cap only CLIP inference batch memory.
encode=original.model.encode_image
checked_batch=False
def bounded_encode(x):
    global checked_batch
    if not checked_batch and len(x)>1:
        sample=x[:16]
        with torch.no_grad():
            a=encode(sample).float();b=torch.cat([encode(c) for c in sample.split(8)]).float()
            similarity=torch.nn.functional.cosine_similarity(a,b).min().item()
        if similarity<.9999:raise ValueError('CLIP inference batching changed embeddings unexpectedly')
        record['batch_equivalence_min_cosine']=similarity
        checked_batch=True
    return torch.cat([encode(chunk) for chunk in x.split(16)],dim=0)
original.model.encode_image=bounded_encode
sam=original.sam_model_registry['vit_h'](checkpoint='E:/langsplat-data/models/sam_vit_h_4b8939.pth').cuda()
original.mask_generator=original.SamAutomaticMaskGenerator(model=sam,points_per_side=32,
    pred_iou_thresh=.7,box_nms_thresh=.7,stability_score_thresh=.85,crop_n_layers=1,
    crop_n_points_downscale_factor=1,min_mask_region_area=100)
native_nms=original.mask_nms
checked_nms=[]
def verified_nms(masks,scores,**kwargs):
    fast=mask_nms(masks,scores,**kwargs)
    if len(checked_nms)<4:
        print('Checking identical NMS input',len(checked_nms)+1,'masks',len(masks),flush=True)
        expected=native_nms(masks,scores,**kwargs)
        if not torch.equal(fast,expected):
            torch.save({'masks':masks,'scores':scores,'expected':expected,'actual':fast,'kwargs':kwargs},
                       'E:/langsplat-data/official/nms-failed-fixture.pth')
            raise ValueError('Optimized NMS differs on identical input')
        checked_nms.append({'masks':len(masks),'identical_indices':True})
        print('PASS identical NMS input',len(checked_nms),flush=True)
    return fast
original.mask_nms=verified_nms
files=sorted((source/'images').glob('*.jpg'));started=time.perf_counter();completed=[]
record={'status':'running','views':len(files),'completed':completed,'resolution':-1,
        'SAM':'official ViT-H generator defaults retained','CLIP_inference_batch':16,
        'adaptation':'stream one view and write immediately; CLIP eval tiles split in batches; no resizing reduction'}
def save():status.write_text(json.dumps(record,indent=2))
save()
try:
    # An actual previously completed full-resolution view gates this optimization.
    first=files[0];verify=Path('E:/langsplat-data/official/teatime-nms-equivalence')
    verify.mkdir(exist_ok=True)
    image=cv2.imread(str(first))
    original.create([torch.from_numpy(image).permute(2,0,1)],[first.name],str(verify))
    expected=np.load(out/(first.stem+'_s.npy'))
    actual=np.load(verify/(first.stem+'_s.npy'))
    record['SAM_rerun_segmentation_bit_exact']=bool(np.array_equal(expected,actual))
    a=np.load(out/(first.stem+'_f.npy'));b=np.load(verify/(first.stem+'_f.npy'))
    record['NMS_identical_input_checks']=checked_nms
    if a.shape==b.shape:
        cosine=(a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
        record['SAM_rerun_min_feature_cosine']=float(cosine.min())
    save()
    for file in files:
        f=out/(file.stem+'_f.npy');s=out/(file.stem+'_s.npy')
        if f.exists() and s.exists():
            features=np.load(f,mmap_mode='r');segments=np.load(s,mmap_mode='r')
            if features.ndim!=2 or features.shape[1]!=512 or segments.shape[0]!=4:raise ValueError('Invalid cached input')
        else:
            image=cv2.imread(str(file));h,w=image.shape[:2]
            if h>1080:image=cv2.resize(image,(int(w/(h/1080)),1080))
            tensor=torch.from_numpy(image).permute(2,0,1)
            original.create([tensor],[file.name],str(out))
        completed.append(file.name);record['elapsed_seconds']=time.perf_counter()-started;save()
        print('Completed native preprocessing',len(completed),'/',len(files),file.name,flush=True)
    record['status']='completed';save()
except Exception as e:
    record['status']='failed';record['error']=repr(e);save();raise

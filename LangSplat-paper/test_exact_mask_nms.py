"""Compare original mask decisions on duplicate and inner-overlap fixtures."""
import torch
import preprocess
from exact_mask_nms import mask_nms

for seed in range(8):
    torch.manual_seed(seed)
    masks=torch.rand(12,37,43)>.6
    masks[1]=masks[0];masks[3]=masks[2];masks[4,:15,:]=False
    scores=torch.linspace(.72,.99,12)
    args=dict(iou_thr=.8,score_thr=.7,inner_thr=.5)
    expected=preprocess.mask_nms(masks,scores,**args)
    actual=mask_nms(masks,scores,**args)
    assert torch.equal(expected,actual),(seed,expected,actual)
print('PASS: eight mask NMS fixtures preserve official indices')

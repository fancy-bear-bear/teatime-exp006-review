"""Same official mask decisions; exact integer intersections via tiled GPU GEMM."""
import torch

def mask_nms(masks,scores,iou_thr=.7,score_thr=.1,inner_thr=.2,**kwargs):
    scores,idx=scores.sort(0,descending=True)
    ordered=masks[idx.view(-1),:];n=len(idx)
    area=torch.sum(ordered,dim=(1,2),dtype=torch.float)
    flat=ordered.reshape(n,-1)
    intersections=torch.zeros((n,n),device='cuda',dtype=torch.float32)
    # All counts are <=730*988 (<2**24), so float32 exactly represents integer sums.
    previous=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        for start in range(0,flat.shape[1],32768):
            block=flat[:,start:start+32768].to(device='cuda',dtype=torch.float32)
            intersections.add_(block@block.T)
    finally:torch.backends.cuda.matmul.allow_tf32=previous
    intersections=intersections.cpu()
    if flat.shape[1]>=2**24:raise ValueError('Image exceeds exact float32 integer-count bound')
    a=intersections/area[:,None];b=intersections/area[None,:]
    upper=torch.ones((n,n),dtype=torch.bool).triu_()
    internal=1-a*b
    inner=torch.where(upper&(a<.5)&(b>=.85),internal,0)
    inner+=torch.where(upper&(a>=.85)&(b<.5),internal,0).T
    iou=(intersections/(area[:,None]+area[None,:]-intersections)).triu_(diagonal=1)
    keep=iou.max(dim=0).values<=iou_thr
    conf=scores>score_thr
    inner_u=torch.triu(inner,diagonal=1).max(dim=0).values<=1-inner_thr
    # Keep the original diagonal=1 behavior, including the first superdiagonal.
    inner_l=torch.tril(inner,diagonal=1).max(dim=0).values<=1-inner_thr
    for flag in [conf,inner_u,inner_l]:
        if flag.sum()==0:
            index=scores.topk(3).indices
            flag[index,0]=True  # Preserve original fallback/shape behavior.
    return idx[keep&conf&inner_u&inner_l]

"""Replay the actual failed backward invocation against the upstream fix."""
from pathlib import Path
import json
import torch
from diff_gaussian_rasterization import _C

source=Path('snapshot_bw.dump')
if not source.exists():raise ValueError('Missing diagnostic snapshot from the failed original kernel')
arguments=torch.load(source,map_location='cpu')
assert arguments[-1] is False
gpu_arguments=tuple(value.cuda() if torch.is_tensor(value) else value for value in arguments)
result=_C.rasterize_gaussians_backward(*gpu_arguments)
torch.cuda.synchronize()
assert all(torch.isfinite(value).all() for value in result)
report={'passed':True,'case':'original full-resolution RGB backward illegal-access snapshot',
        'kernel_fix_commit':'54a37482ce9ef10413df7e2545211a191c644598',
        'input_gaussians':len(arguments[1]),'gradient_shapes':[list(value.shape) for value in result]}
Path('E:/langsplat-setup/official-reference/cuda-fix-replay.json').write_text(json.dumps(report,indent=2))
print('PASS: original failed backward case returns finite gradients under upstream fix')

"""Check score batching and exact mask smoothing against unmodified functions."""
import numpy as np
import torch
import evaluate_iou_loc as official
from evaluate_streamed import exact_fast_smooth,score_latents
from autoencoder.model import Autoencoder

torch.manual_seed(42)
decoder=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).eval()
clip=object.__new__(official.OpenCLIPNetwork)
clip.positives=['a','b'];clip.negatives=['object','things','stuff','texture']
clip.pos_embeds=torch.nn.functional.normalize(torch.randn(2,512),dim=-1)
clip.neg_embeds=torch.nn.functional.normalize(torch.randn(4,512),dim=-1)
latent=torch.randn(3,8,9,3)
with torch.no_grad():
    decoded=decoder.decode(latent.reshape(-1,3)).reshape(3,8,9,512)
    expected=clip.get_max_across(decoded)
    actual=score_latents(latent,decoder,clip,13)
assert torch.allclose(expected,actual,atol=1e-6,rtol=1e-6),(expected-actual).abs().max()
for seed in range(5):
    mask=np.random.RandomState(seed).randint(0,2,(11,13)).astype(np.uint8)
    assert np.array_equal(official.smooth(mask),exact_fast_smooth(mask))
print('PASS: chunked decoded scores match original; smoothing is bit-exact including boundaries')

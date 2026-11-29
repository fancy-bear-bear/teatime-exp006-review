"""Validate all native-size supervision before starting the full training stages."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

parser=argparse.ArgumentParser();parser.add_argument('--encoded',action='store_true');args=parser.parse_args()
source=Path('E:/langsplat-data/lerf_ovs/teatime');images=sorted((source/'images').glob('*.jpg'))
assert len(images)==177
folder=source/('language_features_dim3_retrained177' if args.encoded else 'language_features')
rows=[]
for image in images:
    f=np.load(folder/(image.stem+'_f.npy'));s=np.load(folder/(image.stem+'_s.npy'))
    w,h=Image.open(image).size
    assert (w,h)==(988,730)
    assert f.ndim==2 and f.shape[1]==(3 if args.encoded else 512)
    assert s.shape==(4,h,w) and np.isfinite(f).all() and np.isfinite(s).all()
    assert s.min()>=-1 and s.max()<len(f) and np.array_equal(s,s.astype(np.int64))
    norms=np.linalg.norm(f,axis=-1)
    assert np.all(norms>.99) and np.all(norms<1.01)
    if args.encoded:
        assert np.array_equal(s,np.load(source/'language_features'/(image.stem+'_s.npy')))
    rows.append({'view':image.stem,'vectors':len(f),'valid_levels':[bool((s[i]>=0).any()) for i in [1,2,3]]})
    assert all(rows[-1]['valid_levels'])
out=Path('E:/langsplat-data/official/teatime-'+('encoded' if args.encoded else 'raw')+'-input-validation.json')
out.write_text(json.dumps({'views':177,'all_passed':True,'total_vectors':sum(r['vectors'] for r in rows),'rows':rows},indent=2))
print('PASS: full 177-view feature integrity',folder)

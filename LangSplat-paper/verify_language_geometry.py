"""Confirm actual final models only learned language features, as specified."""
import json
from pathlib import Path
import torch
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--rgb',default='E:/langsplat-data/official/preprocessed/sofa/sofa/chkpnt30000.pth')
parser.add_argument('--trained',default='E:/langsplat-data/official/trained')
parser.add_argument('--scene',default='sofa')
args=parser.parse_args()

rgb,_=torch.load(args.rgb,map_location='cpu')
reports=[]
for level in (1,2,3):
    root=Path(args.trained)/f'{args.scene}_{level}'
    params,step=torch.load(root/'chkpnt30000.pth',map_location='cpu')
    assert step==30000 and len(params)==13
    assert all(torch.equal(params[i],rgb[i]) for i in range(1,7))
    assert torch.isfinite(params[7]).all() and params[7].abs().sum()>0
    assert [g['name'] for g in params[11]['param_groups']]==['language_feature']
    reports.append({'level':level,'steps':step,'points':len(params[1]),
                    'geometry_color_opacity_bit_identical_to_rgb_init':True,
                    'only_language_feature_optimizer_group':True})
    del params
Path(args.trained,f'{args.scene}-verification.json').write_text(json.dumps(reports,indent=2))
print('PASS: all three final language models preserve RGB parameters exactly and train only language features')

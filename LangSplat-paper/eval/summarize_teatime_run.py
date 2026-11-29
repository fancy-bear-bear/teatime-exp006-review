"""Report the completed fixed-protocol paired run without selecting a model."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

root=Path('E:/langsplat-data/official');out=root/'trained/teatime-report';out.mkdir(exist_ok=True)
author=root/'author-control/teatime-recheck-20261117';own=root/'trained/teatime-eval-original'
a=json.loads((author/'metrics.json').read_text());s=json.loads((own/'metrics.json').read_text())
ref={(r['frame'],r['query']):r for r in a['rows']};pairs=[]
for r in s['rows']:
    other=ref[(r['frame'],r['query'])]
    pairs.append({'frame':r['frame'],'query':r['query'],'author_iou':other['iou'],'self_iou':r['iou'],
        'difference_pp':100*(r['iou']-other['iou']),'author_level':other['chosen_level'],'self_level':r['chosen_level']})
assert len(pairs)==59 and len(ref)==59
by_frame={str(f):{k:sum(r[k] for r in pairs if r['frame']==f)/sum(r['frame']==f for r in pairs)
                  for k in ['author_iou','self_iou','difference_pp']} for f in sorted(set(r['frame'] for r in pairs))}
report={'protocol':s['protocol'],'author_mean_iou':a['mean_iou'],'self_mean_iou':s['mean_iou'],
    'difference_pp':100*(s['mean_iou']-a['mean_iou']),'author_localization':a['localization_accuracy'],
    'self_localization':s['localization_accuracy'],'by_frame':by_frame,
    'worst_pairs':sorted(pairs,key=lambda r:r['difference_pp'])[:8],
    'best_pairs':sorted(pairs,key=lambda r:-r['difference_pp'])[:5],'pairs':pairs}
(root/'trained/teatime-comparison.json').write_text(json.dumps(report,indent=2))
x=list(range(len(by_frame)));fig,ax=plt.subplots(figsize=(9,4))
ax.bar([v-.18 for v in x],[100*r['author_iou'] for r in by_frame.values()],.36,label='Author control')
ax.bar([v+.18 for v in x],[100*r['self_iou'] for r in by_frame.values()],.36,label='Self-trained')
ax.set_xticks(x);ax.set_xticklabels(['Frame '+f for f in by_frame]);ax.set_ylim(0,100)
ax.set_ylabel('Mean query IoU (%) within each view');ax.set_title('Teatime: same released LERF evaluation protocol')
ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'per-view-comparison.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,4,figsize=(15,3.5))
images=[Path('E:/langsplat-data/lerf_ovs/teatime/images/frame_00129.jpg'),own/'gt/frame_00129/apple.jpg',
        author/'00129/chosen_apple.png',own/'00129/chosen_apple.png']
labels=['RGB view 129','GT visualization','Author: apple IoU 95.38%','Self: apple IoU 45.22%']
for ax,path,label in zip(axes,images,labels):ax.imshow(Image.open(path),cmap='gray',vmin=0,vmax=255);ax.set_title(label);ax.axis('off')
fig.suptitle('Representative residual error: extra regions in the self-trained apple mask')
fig.tight_layout();fig.savefig(out/'apple-error-comparison.png',dpi=150);plt.close(fig)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
repo=Path(__file__).resolve().parents[1]
artifacts=[root/'teatime-rgb30000-fixed/chkpnt30000.pth',repo/'autoencoder/ckpt/teatime-original-177/best_ckpt.pth']
artifacts += [root/f'trained/teatime_{i}/chkpnt30000.pth' for i in [1,2,3]]
manifest={'scope':'self-generated weights stay local; hashes identify this completed round',
    'artifacts':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in artifacts]}
(out/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2))
print('Saved paired report, visualizations and weight manifest',out)

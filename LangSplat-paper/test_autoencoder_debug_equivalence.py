"""Compare debug tracing on/off using actual native-scene training features."""
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'autoencoder'))
from model import Autoencoder

torch.set_num_threads(1);torch.manual_seed(0)
x=torch.from_numpy(np.load('E:/langsplat-data/lerf_ovs/teatime/language_features/frame_00001_f.npy')[:64]).cuda()
a=Autoencoder([256,128,64,32,3],[16,32,64,128,256,256,512]).cuda();b=copy.deepcopy(a)
results=[]
for mode,model in [(True,a),(False,b)]:
    optimizer=torch.optim.Adam(model.parameters(),lr=.0007);losses=[]
    torch.cuda.synchronize();started=time.perf_counter()
    with torch.autograd.set_detect_anomaly(mode):
        for _ in range(5):
            y=model.decode(model.encode(x))
            loss=((y-x)**2).mean()+.001*(1-torch.nn.functional.cosine_similarity(y,x,dim=0).mean())
            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
    torch.cuda.synchronize()
    results.append({'anomaly_debug':mode,'seconds':time.perf_counter()-started,'losses':losses})
error=max(float((a.state_dict()[k]-b.state_dict()[k]).abs().max()) for k in a.state_dict())
assert error==0 and results[0]['losses']==results[1]['losses']
report={'passed':True,'max_parameter_and_buffer_difference':error,'results':results,
        'scope':'five-step numerical equivalence; later CUDA trajectories not guaranteed bitwise'}
Path('E:/langsplat-data/official/teatime-ae-debug-equivalence.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

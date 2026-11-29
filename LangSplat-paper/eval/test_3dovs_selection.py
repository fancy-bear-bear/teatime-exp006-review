"""Selection must depend on predicted scores only, including empty masks."""
import numpy as np
from evaluate_3dovs_original import select_level,calibrated_selection

scores=np.array([[[.5,.5],[.5,.5]],[[.8,.2],[.2,.2]],[[.3,.3],[.3,.3]]])
level,mask,response=select_level(scores)
assert level==1 and np.array_equal(mask,np.array([[True,False],[False,False]]))
assert np.allclose(response,[.5,.8,0.])
level,mask,response=select_level(np.full((3,2,2),.2))
assert level==0 and not mask.any() and not response.any()
print('PASS: predicted-mask confidence chooses level; empty-mask case is defined; no GT input')

# Calibration must handle flat maps and preserve masks under positive affine scaling.
level,mask,response=calibrated_selection(np.full((3,64,64),.3,dtype=np.float32))
assert not mask.any() and np.isfinite(response).all()
grid=np.zeros((3,64,64),np.float32);grid[:,16:48,16:48]=1
a=calibrated_selection(grid)[1];b=calibrated_selection(grid*.2+.1)[1]
assert a.any() and np.array_equal(a,b)
assert not a[0,0] and a[32,32]
print('PASS: separate calibrated profile handles flat maps and positive affine score scaling')

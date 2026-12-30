"""Local weights from the fixed-budget runs and the selected-checkpoint loss."""
import torch
import numpy as np
import torch.nn.functional as F
from model import criterion

MODES = {"base": 0, "cop": 2, "lpr": 5, "crackcells": 4, "product": 1, "distance": 4, "random": 4}

def weights(b,k,r,c,dist):
 # first grid boundary in nonnegative quadrant is r,c
 a,l=(-r)%k,(-c)%k
 gt=F.pad(b,(l,(-224-l)%k,a,(-224-a)%k))
 m=F.max_pool2d(gt,k).repeat_interleave(k,2).repeat_interleave(k,3)[:,:,a:a+224,l:l+224]
 if not dist:return m
 reached=b
 w=b
 for d in range(1,k):
  wider=F.max_pool2d(reached,3,1,1)
  ring=wider-reached
  w=w+ring*((ring*m).sum((2,3),keepdim=True)/ring.sum((2,3),keepdim=True).clamp_min(1))
  reached=wider
 return w

def objective(out, y, method, origin=0, offsets=None, width=4):
    if method not in ("distance", "random", "crackcells") or (
            method == "crackcells" and origin == 0 and width == 4):
        return criterion(out, y)
    z, q, _ = out
    if method == "random":
        w = torch.cat([weights(t, 4, int(i), int(j), False)
                       for t, (i, j) in zip(y.split(1), offsets)])
    else:
        w = weights(y, width, origin, origin, method == "distance")
    per = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    local = (per * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1)
    return criterion((z, q, None), y) + 0.5 * local.mean()

def make_masks(y,t):
 # y original label, no interpolation
 n,H,W=y.shape
 on=np.pad(y,((0,0),(t,t),(t,t))).reshape(n,(H+2*t)//4,4,(W+2*t)//4,4).any(axis=(2,4))
 on=on.repeat(4,1).repeat(4,2)[:,t:t+H,t:t+W]
 w=y.astype(np.float32)
 assert np.all(on[y])
 reached=y
 for d in range(1,4):
  a=reached.copy();a[:,1:] |=reached[:,:-1]; a[:,:-1]|=reached[:,1:]
  b=a.copy(); b[:,:,1:] |=a[:,:,:-1]; b[:,:,:-1]|=a[:,:,1:]
  m=b & ~reached
  v=(on & m).sum((1,2)) / m.sum((1,2)).clip(min=1)
  w+=v[:,None,None].astype(np.float32)*m
  assert np.abs((w*m).sum((1,2),dtype=np.float64)-(on&m).sum((1,2))).max()<0.001
  reached=b
 assert np.all(~on|reached)
 mass=on.sum((1,2))
 assert np.max(np.abs(mass-w.sum((1,2),dtype=np.float64)))<.001
 return on.astype(np.float32),w,mass

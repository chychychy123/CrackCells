"""One pass on all 100 externally sourced masonry images per fixed endpoint."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np
import torch
from train import sha,save,read,pixel_counts
from model import Net,evidence
root=Path(sys.argv[1]).resolve()
start=time.monotonic()
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
assert (root/'logs'/'exitcode').read_text().strip()=='0'
data=root/'data'
met=read(data/'Masonry.json')
npz=data/'Masonry.npz'
assert sha(npz)==met['sha'] and len(met['records'])==100 and met['duplicate_images']==0
dslist=['DeepCrack','CrackForest','CrackTree260']
arms=['B','P','J0','J2','D0','D2']
def thash(xx):return hashlib.sha256(xx.tobytes()).hexdigest()
with np.load(npz) as f:
 x=f['x'];y=f['y'];ids=f['ids']
assert x.shape==y.shape==(100,224,224)
for j,v in enumerate(met['records']):
 assert ids[j]==v['id'] and thash(x[j])==v['x'] and thash(y[j])==v['y']
for ds in dslist:assert set(read(data/(ds+'.json'))['x']).isdisjoint(v['x'] for v in met['records'])
print('External set verified',len(ids),sha(npz),torch.cuda.get_device_name(),flush=True)
dest=root/'external';dest.mkdir()
tx=torch.from_numpy(x).cuda().float()[:,None]/255
ty=torch.from_numpy(y).cuda().float()[:,None]
def modelsha(net):
 h=hashlib.sha256()
 for v in net.state_dict().values():h.update(v.cpu().numpy().tobytes())
 return h.hexdigest()
for ds in dslist:
 for seed in [1240,1241,1242]:
  for arm in arms:
   name=ds+'_'+arm+'_'+str(seed)
   src=root/'runs'/name
   ref=read(src/'complete.json');assert ref['seed']==seed and ref['arm']==arm and ref['ds']==ds and ref['steps']==720
   ckpt=src/'last.pt'
   h=sha(ckpt);assert h==ref['files']['last.pt']
   net=Net(0 if arm=='B' else 2 if arm=='P' else 4)
   # Checkpoint from our own completed queue after SHA verification, includes RNG.
   state=torch.load(ckpt,map_location='cpu',weights_only=False)
   assert state['steps']==720 and state['seed']==seed
   net.load_state_dict(state['weights'],strict=True);del state
   net=net.cuda().to(memory_format=torch.channels_last).eval()
   before=modelsha(net)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    z=torch.cat([net(evidence(chunk,0).contiguous(memory_format=torch.channels_last))[0] for chunk in tx.split(16)])
   assert torch.isfinite(z).all() and modelsha(net)==before
   prob=z.float().sigmoid()[:,0].cpu().numpy();counts=pixel_counts(z,ty).cpu().numpy()
   assert np.array_equal(prob>.5,(z[:,0]>0).cpu().numpy())
   out=dest/name;out.mkdir()
   np.savez_compressed(out/'pred.npz',ids=ids,prob=prob,counts=counts)
   save(out/'complete.json',dict(name=name,weight=h,examples=len(x),state_before_after=before,input=met['sha'],sha=sha(out/'pred.npz'),seconds=time.monotonic()-start))
   print(name,'complete',round(time.monotonic()-start,2),flush=True)
   assert time.monotonic()-start<1800
print('CLOSED 5400 predictions',flush=True)

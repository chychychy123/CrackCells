from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from model import Net,evidence
from queue_grid import sha,save,read
here=Path(__file__).resolve().parent
r=here.parent;sets=['DeepCrack','CrackForest','CrackTree260']
p=here/'paved.npz'
meta=read(p.with_suffix('.json'));assert sha(p)==meta['sha']
with np.load(p) as f:x,ids=f['x'],f['ids']
rows=meta['manifest']
assert len(x)==len(ids)==len(rows)==498 and [t['id'] for t in rows]==ids.tolist()
assert [hashlib.sha256(a.tobytes()).hexdigest() for a in x]==[t['x'] for t in rows]
known={s for ds in sets for sub in (r/'test',r.parent/'data') for s in read(sub/(ds+'.json'))['x']}
known.update([t['x'] for t in read(r/'independent'/'road.json')['manifest']])
with np.load(r.parent/'data'/'Masonry.npz') as f:known.update([hashlib.sha256(a.tobytes()).hexdigest() for a in f['x']])
idx=[i for i,t in enumerate(rows) if t['x'] not in known];ids=ids[idx];save(here/'retained.json',dict(ids=ids.tolist(),excluded=[t['id'] for t in rows if t['x'] in known]))
print('retained',len(ids),flush=True)
assert torch.cuda.device_count()==1
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
x=torch.from_numpy(x[idx]).cuda().float()[:,None]/255
def mh(m):
 h=hashlib.sha256()
 for t in m.state_dict().values():h.update(t.cpu().numpy().tobytes())
 return h.hexdigest()
dest=here/'pred';dest.mkdir(exist_ok=True)
for ds in sets:
 for seed in (1240,1241,1242):
  pair=set()
  for arm in ['B','J0','D0','J2','D2']:
   name=ds+'_'+arm+'_'+str(seed)
   run=r.parent/'runs'/name
   rec=read(run/'complete.json');ck=run/'last.pt';assert sha(ck)==rec['files']['last.pt']
   assert rec['steps']==720 and rec['seed']==seed and rec['arm']==arm
   pair.add((rec['common'],rec['order']))
   out=dest/(name+'.npz');info=out.with_suffix('.json')
   if info.exists():
    assert read(info)['pred']==sha(out);continue
   net=Net(0 if arm=='B' else 4)
   net.load_state_dict(torch.load(ck,weights_only=False,map_location='cpu')['weights'])
   net=net.cuda().to(memory_format=torch.channels_last).eval();h=mh(net)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    z=torch.cat([net(evidence(t,0).contiguous(memory_format=torch.channels_last))[0] for t in x.split(16)])
    assert torch.isfinite(z).all() and h==mh(net)
    pred=z[:,0].float().sigmoid().cpu().numpy()
   np.savez(out,prob=pred,ids=ids)
   save(info,dict(name=name,source=ds,arm=arm,seed=seed,pred=sha(out),state=h,weight=rec['files']['last.pt'],data=meta['sha']))
   print(name,len(ids),time.strftime('%FT%T%z'),flush=True)
  assert len(pair)==1
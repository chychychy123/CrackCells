"""Forward-only transfer, no tuning or label access inside the model loop."""
from pathlib import Path
from model import Net,evidence
from queue_grid import sha,save,read
import torch,numpy as np,time,hashlib
p=Path("independent/road.npz")
meta=read(p.with_suffix(".json"));assert sha(p)==meta['sha']
with np.load(p) as f:x,ids=f['x'],f['ids']
records=meta['manifest']
assert [r['id'] for r in records]==ids.tolist()
assert [hashlib.sha256(a.tobytes()).hexdigest() for a in x]==[r['x'] for r in records]
sets=['DeepCrack','CrackForest','CrackTree260']
checks={}
for ds in sets:
 for sub in ('../data','test'):
  known=set(read(Path(sub)/(ds+'.json'))['x']);checks[sub+ds]=[a['id'] for a in records if a['x'] in known]
print(checks)
skip=set(sum(checks.values(),[]));idx=[i for i,k in enumerate(ids) if k not in skip]
ids=ids[idx];save(Path('independent/overlap.json'),dict(hits=checks,ids=ids.tolist()))
assert torch.cuda.device_count()==1
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.13)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
x=torch.from_numpy(x[idx]).cuda().float()[:,None]/255
def mh(m):
 h=hashlib.sha256()
 for t in m.state_dict().values():h.update(t.cpu().numpy().tobytes())
 return h.hexdigest()
dest=Path('road_preds');dest.mkdir(exist_ok=True)
for arm in ['B','J0','D0','A','O']:
 for ds in sets:
  for seed in (1240,1241,1242):
   orbit=arm in ('A','O')
   name=('orbit_' if orbit else '')+ds+'_'+arm+'_'+str(seed)
   run=Path('runs' if orbit else '../runs')/name
   if orbit:
    for _ in range(3600):
     if (run/'complete.json').exists():break
     time.sleep(2)
   rec=read(run/'complete.json')
   ck=run/'last.pt';assert sha(ck)==rec['files']['last.pt']
   assert rec['steps']==720 and rec['seed']==seed and rec['arm']==arm
   out=dest/(name+'.npz');info=out.with_suffix('.json')
   if info.exists():
    assert read(info)['pred']==sha(out);continue
   net=Net(0 if arm=='B' else 4)
   net.load_state_dict(torch.load(ck,weights_only=False,map_location='cpu')['weights'])
   net=net.cuda().to(memory_format=torch.channels_last).eval();h=mh(net)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    z=torch.cat([net(evidence(t,0).contiguous(memory_format=torch.channels_last))[0] for t in x.split(16)])
    assert torch.isfinite(z).all() and h==mh(net)
    pred=z[:,0].float().sigmoid().cpu().numpy()
   np.savez_compressed(out,prob=pred,ids=ids)
   save(info,dict(name=name,source=ds,arm=arm,seed=seed,pred=sha(out),state=h,weight=rec['files']['last.pt'],data=meta['sha']))
   print(name,len(ids),flush=True)

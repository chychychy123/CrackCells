"""Run once for previously fixed endpoints. Shifts are applied only at evaluation."""
import sys,os,time,json,hashlib,torch,numpy as np
from pathlib import Path
from model import Net,evidence
from queue_grid import save,read,sha
r=Path(__file__).resolve().parents[1]
late=sys.argv[1]=='late'; sets=['CrackForest','CrackTree260','DeepCrack']
torch.set_num_threads(2)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.15)
raw={}
for ds in sets:
 f=r/'test'/(ds+'.npz');man=read(f.with_suffix('.json'))
 assert sha(f)==man['sha']
 with np.load(f) as a:x,y,ids=a['x'],a['y'],a['ids']
 assert len(x)=={'DeepCrack':237,'CrackForest':24,'CrackTree260':50}[ds]
 assert list(ids)==man['ids'] and y.dtype==np.bool_
 assert not set(man['x'])&set(read(r.parent/'data'/(ds+'.json'))['x'])
 raw[ds]=(torch.from_numpy(x).cuda().float()[:,None]/255,ids)
def statehash(net):
 h=hashlib.sha256()
 for v in net.state_dict().values():h.update(v.cpu().numpy().tobytes())
 return h.hexdigest()
out=r/'predictions';out.mkdir(exist_ok=True)
def run(ds,seed,arm):
 n=('long_' if late else '')+ds+'_'+arm+'_'+str(seed)
 src=(r if late else r.parent)/'runs'/n
 if late:
  for j in range(7500):
   if (src/'complete.json').exists():break
   time.sleep(2)
 ref=read(src/'complete.json')
 assert ref['seed']==seed and ref['arm']==arm and ref['steps']==(1440 if late else 720)
 dest=out/n
 if (dest/'receipt.json').exists():
  rec=read(dest/'receipt.json'); assert all(sha(dest/k)==v for k,v in rec['files'].items());return
 dest.mkdir()
 ck=src/'last.pt'
 assert sha(ck)==ref['files']['last.pt']
 state=torch.load(ck,map_location='cpu',weights_only=False)
 assert state['steps']==ref['steps'] and state['seed']==seed
 net=Net(0 if arm=='B' else 2 if arm=='P' else 4)
 net.load_state_dict(state['weights'],strict=True);del state
 net=net.cuda().to(memory_format=torch.channels_last).eval()
 before=statehash(net)
 cnt=0
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for target in sets:
   full=arm in ['B','J0','D0'] and not late
   if not full and ds!=target:continue
   x,ids=raw[target]
   shifts=[(0,0)]
   if full and ds==target:shifts.extend([(0,1),(0,-1),(1,0),(-1,0)])
   border=torch.nn.functional.pad(x,(1,1,1,1),mode='replicate')
   for dy,dx in shifts:
    u=border[:,:,1-dy:225-dy,1-dx:225-dx]
    if not dx and not dy:assert torch.equal(x,u)
    z=torch.cat([net(evidence(t,0).contiguous(memory_format=torch.channels_last))[0] for t in u.split(16)])
    assert torch.isfinite(z).all()
    p=z[:,0].float().sigmoid().cpu().numpy()
    counts=np.count_nonzero(p>.5,axis=(1,2))
    np.savez(dest/f'{target}_{dy}_{dx}.npz',prob=p,ids=ids,counts=counts)
    cnt+=len(ids)
 assert statehash(net)==before
 save(dest/'receipt.json',dict(run=n,seed=seed,arm=arm,ds=ds,source=ref,model_before_after=before,images=cnt,files={k.name:sha(k) for k in dest.iterdir()}))
 print(n,'SAVED',cnt,time.strftime('%FT%T%z'),flush=True)
for ds in (['CrackForest','CrackTree260','DeepCrack'] if not late else sets):
 for seed in ([1240,1241,1242] if not late or ds=='CrackTree260' else [1240]):
  for arm in (['B','J0','D0'] if late else ['B','J0','D0','P','J2','D2']):run(ds,seed,arm)
print('EVALUATION COMPLETE',sys.argv[1])
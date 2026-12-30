import torch,sys,time,os,random,numpy as np
from pathlib import Path
import queue_grid as q
r=Path(__file__).resolve().parents[1]
assert r==q.R
sets=['CrackForest','CrackTree260','DeepCrack']
def init():
 torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
 torch.cuda.set_per_process_memory_fraction(.15)
 print(time.strftime('%FT%T%z'),torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,np.__version__,sys.version,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
def meta(ds,s):
 ref=q.read(r.parent/'runs'/f'{ds}_J0_{s}'/'complete.json')
 assert ref['arm']=='J0' and ref['seed']==s and ref['steps']==720
 p=r/'runs'/f'res_{ds}_Rnd_{s}'
 return ref,p
def audit(ds,s):
 ref,p=meta(ds,s)
 a=q.read(p/'complete.json')
 assert a['seed']==s and a['arm']=='Rnd' and a['steps']==720
 assert ref['order']==a['order'] and a['common']==ref['common']
 assert all(q.sha(p/k)==v for k,v in a['files'].items())
 assert np.array_equal(np.load(p/'phases.npy'),np.random.default_rng(200000+s).integers(0,4,(720,16,2)))
 assert len((p/'history.jsonl').read_text().splitlines())==24
 print(ds,s,'audit ok',flush=True)
if __name__=='__main__':
 init()
 seed=int(sys.argv[1])
 assert seed in (1241,1242)
 for d in sets:
  a,p=meta(d,seed);assert not p.exists()
  audit(d,1240)
  q.main(d,seed,'Rnd',q.data(d),'res',720)
  audit(d,seed)

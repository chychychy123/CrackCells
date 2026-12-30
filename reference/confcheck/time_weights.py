from fit import init,q,torch,sets,r,np
import time,os,csv
from pathlib import Path
import torch.nn.functional as F
import orbit_weights
init()
torch.set_grad_enabled(False)
# 16 fit masks from all three datasets. Use one shared tensor.
y=torch.cat([q.data(ds)[2][:k] for ds,k in zip(sets,[5,5,6])])
init_rng=np.random.default_rng(201240);ph=init_rng.integers(0,4,size=(16,2))
names=['Joint','Distance','Phase','Full','Random']
def norm(m):return m/m.sum((2,3),keepdim=True).clamp_min(1)
def project(m):
 reach=y;a=y*m
 for d in range(3):
  next=F.max_pool2d(reach,3,1,1);ring=next-reach
  a=a+ring*((ring*m).sum((2,3),keepdim=True)/ring.sum((2,3),keepdim=True).clamp_min(1))
  reach=next
 return a
def cell(a,b):return q.weights(y,4,a,b,False)
def random_grid():
 return norm(torch.cat([q.weights(y[i:i+1],4,int(a),int(b),False) for i,(a,b) in enumerate(ph)]))
def allph():
 return torch.stack([norm(cell(a,b)) for a,b in np.ndindex(4,4)]).mean(0)
functions=[lambda:norm(cell(0,0)),lambda:norm(q.weights(y,4,0,0,True)),allph,lambda:project(allph()),random_grid]
a,o=orbit_weights.make(y[:,0].cpu().numpy())[:2]
from phases import occupancy
yn=y[:,0].cpu().numpy().astype(bool)
h=np.stack([occupancy(yn[i:i+1],4,int(m),int(n))[0] for i,(m,n) in enumerate(ph)])
ran=h/np.maximum(1,h.sum((1,2))[:,None,None])
base=occupancy(yn,4,0,0);base=base/np.maximum(1,base.sum((1,2))[:,None,None])
refs=[base,project(torch.tensor(base[:,None],device='cuda')).cpu().numpy()[:,0],a,o,ran]
for i,f in enumerate(functions):
 a=f()[:,0].cpu().numpy();err=np.abs(a-refs[i]).max()
 print(names[i],err,flush=True);assert err<1e-7
 for _ in range(10):f()
torch.cuda.synchronize()
with Path(__file__).with_name('timing.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['cycle','position','name','ms_per_batch'])
 for k in range(30):
  for i in range(5):
   j=(k+i)%5;run=functions[j];torch.cuda.synchronize();t=time.perf_counter()
   for _ in range(20):b=run()
   torch.cuda.synchronize();w.writerow([k,i,names[j],1e3*(time.perf_counter()-t)/20])

"""Decompose normalized weights over origins and distance classes. Train masks only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,csv
from pathlib import Path
from phases import occupancy,SPLITS
out=[]
for ds,(n,_) in SPLITS.items():
 src=np.load('../data/'+ds+'.npz');y=src['y'][:n];ids=src['ids'][:n]
 z=np.load(f'tables/orbit_budget_{ds}.npz')
 assert ids.tolist()==z['ids'].tolist()
 total,var,local,fixed=z['energy'].T
 # energy of the distance profile in each phase, summed over disjoint shells
 masks=[y]
 reach=y
 for _ in range(3):
  r=reach.copy();r[:,1:]|=reach[:,:-1];r[:,:-1]|=reach[:,1:]
  s=r.copy();s[:,:,1:]|=r[:,:,:-1];s[:,:,:-1]|=r[:,:,1:]
  masks.append(s&~reach);reach=s
 sizes=np.stack([a.sum((1,2)) for a in masks])
 b=[]
 for i,j in np.ndindex(4,4):
  m=occupancy(y,4,i,j)
  N=m.sum((1,2))
  assert (N==z['mass'][:,4*i+j]).all()
  b.append(np.stack([(t&m).sum((1,2)) for t in masks])/N.clip(1))
 am=np.stack(b)
 proj=(am**2/sizes.clip(1)).sum(1).mean(0)
 prof=(am.var(0)/sizes.clip(1)).sum(0)
 assert np.max(abs(proj-prof-fixed))<1e-12 and np.min(var-prof)>-1e-12
 for i,id in enumerate(ids):
  out.append(dict(dataset=ds,image=id,total=total[i],profile=prof[i],interaction=var[i]-prof[i],within=local[i],kept=fixed[i]))
 print(ds,100*np.array([prof.sum(),(var-prof).sum(),local.sum(),fixed.sum()])/total.sum())
with open("tables/budget.csv","w") as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)

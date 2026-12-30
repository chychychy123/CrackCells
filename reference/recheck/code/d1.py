"""Post-hoc control: all comparisons restricted to distance 1, same seeds and endpoints."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import phases as p
import numpy as np,csv
from pathlib import Path
root=Path('..');out=[]
for ds in p.SPLITS:
 y,ids=p.validation(root/'data'/(ds+'.npz'),ds)
 near,labels,pop,freq=p.groups(y,2)
 # distance one itself is independent of scoring origin and cell size
 for k in [2,3,4,5,8]:
  for arch,modes in p.DESIGN[k].items():
   for suffix,origin in modes.items():
    jf=p.run_path(root,ds,arch,'J'+suffix);df=p.run_path(root,ds,arch,'D'+suffix)
    j=p.midranks(p.load_run(jf,y,ids)[0],y,near);d=p.midranks(p.load_run(df,y,ids)[0],y,near)
    z=j-d;shift=origin if suffix!=next(iter(modes)) else (k//2,k//2)
    for si in range(k*k):
     a,b=divmod(si,k)
     hit=p.occupancy(y,k,a,b).ravel()[near]
     assert hit.any() and (~hit).any()
     out.append(dict(dataset=ds,arch=arch,k=k,suffix=suffix,train_r=origin[0],train_c=origin[1],row=a,col=b,occupied=int(hit.sum()),empty=int((~hit).sum()),C1_pp=float(100*(z[hit].mean()-z[~hit].mean()))))
assert len(out)==1044,len(out)
with open('tables/common_d1.csv','w') as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
print('ok',len(out))
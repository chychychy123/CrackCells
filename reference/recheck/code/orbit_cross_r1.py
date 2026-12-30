"""Cell entry/exit in original coordinates. Input is cvstudy."""
from pathlib import Path
import sys,os,json,csv,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
r=Path(sys.argv[1]);sets=['DeepCrack','CrackForest','CrackTree260']
C=np.s_[:,8:-8,8:-8]
def occ(y):
 return y.reshape(len(y),56,4,56,4).any((2,4)).repeat(4,1).repeat(4,2)
def tab(name,rows):
 with (r/'merged_r1'/('switch_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(src,dy,dx):
 p=src/f'{ds}_{dy}_{dx}.npz';rd=json.loads((src/'receipt.json').read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==rd['files'][p.name]
 with np.load(p) as z:
  assert np.array_equal(z['ids'],ids)
  return z['prob'][:,8+dy:216+dy,8+dx:216+dx]
scores=[];output=[];details=[]
for ds in sets:
 test=np.load(r/'test'/(ds+'.npz'));y=test['y'];ids=test['ids'];n=len(y)
 old=occ(y)[C]; yy=np.pad(y,((0,0),(1,1),(1,1)));reached=y;dist=np.zeros_like(old,'u1')
 for d in range(1,4):
  a=reached.copy();a[:,1:]|=reached[:,:-1];a[:,:-1]|=reached[:,1:]
  b=a.copy();b[:,:,1:]|=a[:,:,:-1];b[:,:,:-1]|=a[:,:,1:]
  dist[(b&~reached)[C]]=d;reached=b
 rng=np.random.default_rng(20261220)
 il=rng.integers(n,size=(10000,n));sl=rng.integers(3,size=(10000,3))
 counts=np.array([np.bincount(h,minlength=n) for h in il],dtype='d')
 phases={}
 for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
  translated=yy[:,1-dy:225-dy,1-dx:225-dx]
  new=occ(translated)[:,8+dy:216+dy,8+dx:216+dx]
  assert np.array_equal(translated[:,8+dy:216+dy,8+dx:216+dx],y[C])
  sel=(new!=old)&(dist>0)
  j=np.flatnonzero(sel);binid=(j//(208*208))*6+(dist.ravel()[j]-1)*2+old.ravel()[j]
  phases[dy,dx]=(j,binid)
 means={};boots={}
 for arm in ['B','J0','D0','A','O']:
  mat=[]
  for seed in [1240,1241,1242]:
   src=r/'predictions'/(('orbit_' if arm in ['A','O'] else '')+ds+'_'+arm+'_'+str(seed));clean=load(src,0,0);hist=[]
   for (dy,dx),(j,binid) in phases.items():
    base=clean.ravel()[j];shift=load(src,dy,dx).ravel()[j]
    delta=shift.astype(float)-base
    z=np.stack([np.bincount(binid,weights=v,minlength=n*6).reshape(n,3,2) for v in [np.ones(len(j)),delta,(shift>.5).astype(float)-(base>.5),np.abs(delta)]],axis=-1)
    hist.append(z)
    for i in range(n):
     for d in range(3):
      for e in range(2):
       f=z[i,d,e]
       details.append(dict(dataset=ds,arm=arm,seed=seed,image=ids[i],dy=dy,dx=dx,d=d+1,transition=['enter','exit'][e],n=int(f[0]),sum_dp=f[1],sum_flip=f[2],sum_abs=f[3]))
   agg=sum(hist);mat.append(agg)
   total=agg.sum(0)
   assert np.all(total[:,:,0]>0)
   av=total[:,:,1:]/total[:,:,:1]
   for i,k in enumerate(['prob','binary','mae']):
    scores.append(dict(dataset=ds,seed=seed,arm=arm,metric=k,enter=100*av[:,0,i].mean(),exit=100*av[:,1,i].mean(),effect=50*(av[:,1,i]-av[:,0,i]).mean(),pixels=total[:,:,0].sum()))
  for i,k in enumerate(['prob','binary','mae']):
   means[arm,k]=np.array([a['effect'] for a in scores if a['dataset']==ds and a['arm']==arm and a['metric']==k])
   bb=[]
   for a in mat:
    den=counts@a[:,:,:,0].reshape(n,-1); assert np.all(den>0)
    rate=(counts@a[:,:,:,i+1].reshape(n,-1))/den
    bb.append(50*(rate[:,1::2]-rate[:,::2]).mean(1))
   boots[arm,k]=np.array(bb)[sl,np.arange(10000)[:,None]].mean(1)
 for k in ['prob','binary','mae']:
  for a,b in [('B',None),('J0',None),('D0',None),('J0','D0'),('J0','B'),('D0','B'),('A',None),('O',None),('O','J0'),('O','A'),('O','D0'),('A','J0'),('O','B')]:
   v=means[a,k]-(means[b,k] if b else 0);boot=boots[a,k]-(boots[b,k] if b else 0)
   lo,hi=np.percentile(boot,[2.5,97.5])
   output.append(dict(dataset=ds,metric=k,comparison=a+('-'+b if b else ''),mean=v.mean(),lo=lo,hi=hi,positive=sum(v>0)))
 print(ds,len(details),flush=True)
tab('intervals',output);tab('per_seed',scores);tab('sums',details)
print('done')
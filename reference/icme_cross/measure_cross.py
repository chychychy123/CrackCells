from pathlib import Path
import csv,json,hashlib,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
root=Path(__file__).resolve().parent
r=root.parent
C=np.s_[:,8:-8,8:-8]
read=lambda f: json.loads(f.read_text('utf-8-sig'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def occ(y,u):
 n=len(y)
 if not u:return y.reshape(n,56,4,56,4).any((2,4)).repeat(4,1).repeat(4,2)
 a=np.pad(y,((0,0),(2,2),(2,2)))
 return a.reshape(n,57,4,57,4).any((2,4)).repeat(4,1).repeat(4,2)[:,2:-2,2:-2]
def distmap(y):
 dist=np.zeros_like(y,'u1');h=y.copy()
 for d in range(1,4):
  a=h.copy();a[:,1:]|=h[:,:-1];a[:,:-1]|=h[:,1:]
  b=a.copy();b[:,:,1:]|=a[:,:,:-1];b[:,:,:-1]|=a[:,:,1:]
  dist[b&~h]=d;h=b
 return dist
def masks(ds,val):
 p=(r.parent/'data' if val else r/'test')/(ds+'.npz')
 ref=read(p.with_suffix('.json'));assert sha(p)==ref['sha']
 with np.load(p) as f:
  assert list(f['ids'])==ref['ids']
  i=int(f['n']) if val else 0
  return f['ids'][i:],f['y'][i:]
def load(src,dy,dx):
 p=src/f'{ds}_{dy}_{dx}.npz';rd=read(src/'receipt.json')
 assert sha(p)==rd['files'][p.name] and rd['seed']==seed and rd['arm']==arm
 assert rd['source']['files']['last.pt']==ref['files']['last.pt']
 with np.load(p) as z:
  assert np.array_equal(z['ids'],ids)
  prob=z['prob'];assert np.isfinite(prob).all() and np.array_equal(z['counts'],(prob>.5).sum((1,2)))
  return prob[:,8+dy:216+dy,8+dx:216+dx].ravel()
def table(fn,rows):
 with (root/fn).open('w',newline='') as f:
  cw=csv.DictWriter(f,fieldnames=list(rows[0]));cw.writeheader();cw.writerows(rows)
e=[];effects=[];manifest=[]
for ds in ['DeepCrack','CrackForest','CrackTree260']:
 ids,y=masks(ds,False); n=len(y);dmap=distmap(y)[C]
 yy=np.pad(y,((0,0),(1,1),(1,1)))
 vids,v=masks(ds,True);dv=distmap(v)
 shifts=[(1,0),(-1,0),(0,1),(0,-1)]
 bins={}
 for u in [0,2]:
  old=occ(y,u)[C]
  for dy,dx in shifts:
   t=yy[:,1-dy:225-dy,1-dx:225-dx]
   assert np.array_equal(t[:,8+dy:216+dy,8+dx:216+dx],y[C])
   new=occ(t,u)[:,8+dy:216+dy,8+dx:216+dx]
   idx=np.flatnonzero((new!=old)&(dmap>0))
   bins[u,dy,dx]=(idx,(idx//(208*208))*6+(dmap.ravel()[idx]-1)*2+old.ravel()[idx])
 for seed in [1240,1241,1242]:
  common=set()
  for arm in ['J0','D0','J2','D2']:
   name=ds+'_'+arm+'_'+str(seed)
   src=r.parent/'runs'/name
   ref=read(src/'complete.json')
   assert ref['steps']==720 and ref['arm']==arm and ref['seed']==seed
   common.add((ref['common'],ref['order']))
   orig=r/'predictions'/name
   source=orig if arm.endswith('0') else root/'shifted'/name
   assert sha(src/'pred.npz')==ref['files']['pred.npz']
   manifest.append(dict(name=name,weights=ref['files']['last.pt'],validation=sha(src/'pred.npz'),source=sha(source/'receipt.json'),clean=sha(orig/'receipt.json'),**{'init':ref['common'],'order':ref['order']}))
   with np.load(src/'pred.npz') as z:
    assert np.array_equal(vids,z['ids'])
    p=z['prob'].astype(float); assert p.shape==v.shape and p.min()>=0 and p.max()<=1
   m=occ(v,int(arm[-1]))
   for i,row in enumerate(vids):
    M=int(m[i].sum());assert M>0
    loss=-np.log(np.maximum(1-p[i],np.exp(-8.)))
    a=tot=0.
    centered=np.zeros_like(loss)
    for d in range(1,4):
     l=dv[i]==d;h=m[i][l]
     q=h.mean();b=len(h)*q*(1-q);assert b>0
     a+=b*(loss[l][h].mean()-loss[l][~h].mean())
     tot+=b
     centered[l]=h-q
    assert abs(a-(centered*loss).sum())<1e-9
    effects.append(dict(dataset=ds,arm=arm,seed=seed,image=row,M=M,excess=a/(2*M),unitradius=tot/(2*M),normalized=a/tot,capped=int(((loss>=8-1e-12)&(dv[i]>0)).sum()),neg=int((dv[i]>0).sum())))
   c=load(orig,0,0)
   for dy,dx in shifts:
    a=load(source,dy,dx)
    for u in [0,2]:
     j,t=bins[u,dy,dx]
     assert j.size>0
     delta=a[j].astype(float)-c[j]
     z=np.stack([np.bincount(t,weights=w,minlength=n*6).reshape(n,3,2) for w in [np.ones(j.size),delta,(a[j]>.5).astype(float)-(c[j]>.5),abs(delta)]],axis=-1)
     for i,row in enumerate(ids):
      for d in range(3):
       for b in range(2):
        f=z[i,d,b]
        e.append(dict(dataset=ds,arm=arm,seed=seed,image=row,dy=dy,dx=dx,d=d+1,transition=['enter','exit'][b],n=int(f[0]),sum_dp=f[1],sum_flip=f[2],sum_abs=f[3],u=u))
  assert len(common)==1
 print(ds,len(e),len(effects),flush=True)
assert len(e)==311*12*24*2 and len(effects)==121*12
table('sums.csv',e);table('effects.csv',effects);table('manifest.csv',manifest)
print('DONE',flush=True)

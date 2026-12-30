"""CPU only, score stored outputs. Input cvstudy folder."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import numpy as np,sys,hashlib,json,csv
from shiftstats import describe
r=Path(sys.argv[1]).resolve()
late=sys.argv[2]=='late'
sets=['DeepCrack','CrackForest','CrackTree260']
prefix='long' if late else 'end'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(name,rows):
 if not rows:return
 with (r/'merged_r1'/(prefix+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def ap(p,y):
 v,c=np.unique(p[y],return_counts=True)
 tp=c[::-1].cumsum()[::-1]
 den=p.size-np.searchsorted(np.sort(p.ravel()),v,side='left')
 return float(np.dot(c.astype('d'),tp/den)/tp[0])
gt={}
for ds in sets:
 p=r/'test'/(ds+'.npz')
 assert sha(p)==load(p.with_suffix('.json'))['sha']
 z=np.load(p);gt[ds]=(z['y'],z['ids'])
assert (r/'logs'/('late.exitcode' if late else 'orbit_eval.exitcode')).read_text().strip()=='0'
def read(path,d,man):
 p=path/d
 assert sha(p)==man['files'][d]
 with np.load(p) as z:
  y,ids=gt[d.split('_')[0]]
  assert np.array_equal(z['ids'],ids)
  a=z['prob']
  assert a.shape==y.shape and a.dtype==np.float32 and 0<=a.min()<=a.max()<=1
  assert np.array_equal((a>.5).sum((1,2)),z['counts'])
 return a
run=[];images=[];moves=[];brief=[];aggr={};hashes={};tot=0
for src in sets:
 for seed in [1240,1241,1242] if not late or src=='CrackTree260' else [1240]:
  block=set()
  for arm in ['B','J0','D0'] if late else ['B','J0','D0','J2','D2','P','A','O']:
   name=('orbit_' if arm in ['A','O'] else '')+src+'_'+arm+'_'+str(seed)
   path=r/'predictions'/name;man=load(path/'receipt.json')
   ref=man['source'];block.add((ref['common'],ref['order']))
   hashes[name]=sha(path/'receipt.json')
   assert man['run']==name
   cnt=0
   for ds in sets:
    full=not late and arm in ('B','J0','D0','A','O')
    if src!=ds and not full:continue
    prob=read(path,ds+'_0_0.npz',man)
    y,ids=gt[ds];n=len(y);cnt+=n;values=describe(prob,y)
    keys=dict(source=src,target=ds,arm=arm,seed=seed)
    x={k:a.mean() for k,a in values.items()}
    tp=values['TP'].sum()
    x.update(P=tp/max(1,tp+values['FP'].sum()),R=tp/max(1,tp+values['FN'].sum()),AP=ap(prob,y))
    run.append(dict(keys,**x))
    for i in range(n):images.append(dict(keys,image=ids[i],**{k:v[i] for k,v in values.items()}))
    if ds!=src:continue
    buf={k:values[k] for k in ('F1','clDice','width')}
    if full:
     sl=np.s_[8:216,8:216];base=prob[:,sl[0],sl[1]];yc=y[:,sl[0],sl[1]]
     refv=describe(base,yc)
     acc=[]
     for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
      pp=read(path,f'{ds}_{dy}_{dx}.npz',man)[:,8+dy:216+dy,8+dx:216+dx]
      cnt+=n
      desc=describe(pp,yc)
      z={'MAE':np.abs(pp-base).mean(axis=(1,2),dtype='d'),'flips':((pp>.5)!=(base>.5)).mean((1,2))}
      for k in ('F1','clDice','width'):
       z['abs_'+k]=np.abs(desc[k]-refv[k])
       z['signed_'+k]=desc[k]-refv[k]
      acc.append(z)
      for i in range(n):moves.append(dict(keys,image=ids[i],dy=dy,dx=dx,**{k:v[i] for k,v in z.items()}))
     xx={k:np.mean([a[k] for a in acc],0) for k in acc[0]}
     brief.append(dict(keys,**{k:a.mean() for k,a in xx.items()}));buf.update(xx)
    aggr.setdefault((ds,arm),[]).append(buf)
   assert cnt==man['images'];tot+=cnt
  assert len(block)==1,(src,seed)
  print('verified',src,seed,len(run),tot,flush=True)
write('_models',run);write('_per_image',images);write('_directions',moves);write('_sensitivity',brief)
ints=[]
for ds in sets:
 rng=np.random.default_rng(20261220);s=len(aggr[ds,'B']);n=len(gt[ds][0])
 ss=rng.integers(s,size=(10000,s));ii=rng.integers(n,size=(10000,n))
 for a,b in [('D0','J0'),('D0','B'),('J0','B')]+([] if late else [('D0','P'),('J0','P'),('D2','J2'),('O','A'),('O','D0'),('O','J0'),('A','J0'),('O','B'),('A','D0'),('A','B')]):
  for k in aggr[ds,b][0]:
   v=np.stack([r1[k]-r0[k] for r1,r0 in zip(aggr[ds,a],aggr[ds,b])])
   scale=1 if 'width' in k else 100
   boot=v[ss[:,:,None],ii[:,None,:]].mean((1,2))*scale
   lo,hi=np.percentile(boot,[2.5,97.5]);ints.append(dict(dataset=ds,contrast=a+'-'+b,metric=k,mean=v.mean()*scale,lo=lo,hi=hi,seeds=s))
write('_intervals',ints)
assert len(run)==(15 if late else 162)
assert len(moves)==(0 if late else 18660)
assert tot==(1233 if late else 35454),tot
(r/'merged_r1'/(prefix+'_receipt.json')).write_text(json.dumps(dict(passed=True,total=tot,model_files=hashes),indent=2))
print('all done',tot)
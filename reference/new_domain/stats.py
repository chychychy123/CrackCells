from pathlib import Path
import numpy as np, csv,hashlib,json
from phases import groups,midranks,histogram,contrast,occupancy
here=Path(__file__).resolve().parent
r=here.parent;sets=['DeepCrack','CrackForest','CrackTree260']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rd=lambda p:json.loads(p.read_text())
def put(n,z):
 with (here/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(z[0]));w.writeheader();w.writerows(z)
def data():
 p=here/'paved.npz'
 assert sha(p)==rd(here/'paved.json')['sha']
 with np.load(p) as f:ids,y=f['ids'],f['y']
 assert [hashlib.sha256(x.tobytes()).hexdigest() for x in y]==[i['y'] for i in rd(here/'paved.json')['manifest']]
 sel=rd(here/'retained.json')['ids'];y=y[[ids.tolist().index(i) for i in sel]];non=y.any((1,2))
 near,labels,pop,weights=groups(y[non],4);n=len(y)
 per=[];gap=[];scores=[]
 for ds in sets:
  for seed in (1240,1241,1242):
   bins={}
   for arm in ['B','J0','D0','J2','D2']:
    src=here/'pred'/(ds+'_'+arm+'_'+str(seed)+'.npz')
    rec=rd(src.with_suffix('.json'));assert sha(src)==rec['pred']
    with np.load(src) as f:
     assert f['ids'].tolist()==sel
     a=f['prob']
    pred=a>.5
    assert a.shape==y.shape and a.min()>=0 and a.max()<=1
    h=(y&pred).sum((1,2));f=(~y&pred).sum((1,2));m=(y&~pred).sum((1,2))
    den=2*h+f+m
    f1=np.divide(2.*h,den,out=np.ones(n),where=den>0)
    key=dict(dataset=ds,seed=seed,arm=arm)
    scores.append({**key,'F1':f1.mean(),'positiveF1':f1[non].mean(),'any_fp':(f[~non]>0).mean(),'nonempty':int(non.sum()),'n':n,'weight':rec['weight'],'prob':rec['pred']})
    for i,img in enumerate(sel):per.append({**key,'image':img,'F1':f1[i],'TP':h[i],'FP':f[i],'FN':m[i]})
    if arm!='B':
     bins[arm]=histogram(labels,non.sum(),4,midranks(a[non],y[non],near)).sum(0)
   for a,b in [(0,10),(10,0)]:
    t=str(a//5);C=contrast(bins['J'+t],bins['D'+t],pop,weights)[0]
    gap.append(dict(dataset=ds,seed=seed,origin=t,gap=C[a]-C[b],strict=int(C[a]<np.delete(C,a).min()),best=int(C.argmin()),**{'C'+str(i):v for i,v in enumerate(C)}))
 assert len(scores)==45 and len(gap)==18 and len(per)==45*n
 put('external.csv',scores);put('gaps.csv',gap);put('per_image.csv',per)
def curves():
 rows=[]
 for ds in sets:
  t=r/'test'/(ds+'.npz');assert sha(t)==rd(t.with_suffix('.json'))['sha']
  with np.load(t) as z:ids,y=z['ids'],z['y']
  dyx=[(0,1),(0,-1),(1,0),(-1,0)];c=np.s_[:,8:-8,8:-8]
  base=occupancy(y,4,0,0)[c]
  idx={}
  for dy,dx in dyx:
   new=occupancy(np.roll(y,(dy,dx),(1,2)),4,0,0)
   idx[dy,dx]=(new[:,8+dy:216+dy,8+dx:216+dx]!=base)&~y[c]
  for arm in ['B','J0','D0','A','O']:
   for seed in (1240,1241,1242):
    root=r/'predictions'/(('orbit_' if arm in ['A','O'] else '')+ds+'_'+arm+'_'+str(seed))
    files=rd(root/'receipt.json')['files']
    def fetch(d,e):
     p=root/f'{ds}_{d}_{e}.npz';assert sha(p)==files[p.name]
     with np.load(p) as z:
      assert np.array_equal(z['ids'],ids)
      return z['prob'][:,8+d:216+d,8+e:216+e]
    p=fetch(0,0)
    for dy,dx in dyx:
     q=fetch(dy,dx)
     x=np.abs(p.astype('d')-q);flip=(p>.5)!=(q>.5)
     for name,m,v in [('interior',x,flip),('switch',x[idx[dy,dx]],flip[idx[dy,dx]])]:
      cnt=np.bincount(np.ceil(m.ravel()*400).astype(np.int32),minlength=401)
      assert len(cnt)==401 and cnt.sum()==m.size
      rows.append(dict(dataset=ds,arm=arm,seed=seed,dy=dy,dx=dx,region=name,n=m.size,flips=v.sum(),total=m.sum(),**{'n'+str(i):x for i,x in enumerate(cnt)}))
  print('curves',ds,flush=True)
 assert len(rows)==360
 put('tails.csv',rows)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='curves':curves()
 else:data()
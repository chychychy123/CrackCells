"""Select lower median (J-D) near switch absolute change, first seed, 1 right shift."""
import numpy as np, json
from pathlib import Path
mats=[];allr=[]
for ds in ['DeepCrack','CrackForest','CrackTree260']:
 t=np.load('test/'+ds+'.npz')
 x,y,ids=t['x'],t['y'],t['ids'];n=len(x)
 def mask(b):return b.reshape(n,56,4,56,4).any((2,4)).repeat(4,1).repeat(4,2)
 sel=(mask(y)!=np.roll(mask(np.roll(y,1,2)),-1,2))&~y
 sel[:,:8]=sel[:,-8:]=sel[:,:,:8]=sel[:,:,-8:]=False
 def probs(a):
  root=Path('predictions')/f'{ds}_{a}0_1240'
  p,s=(np.load(root/f'{ds}_0_{d}.npz') for d in (0,1))
  assert np.array_equal(p['ids'],ids) and np.array_equal(s['ids'],ids)
  return p['prob'],np.roll(s['prob'],-1,2)
 j,js=probs('J');d,ds1=probs('D')
 cnt=sel.sum((1,2));q=(sel*(abs(js-j)-abs(ds1-d))).sum((1,2),dtype='d')/cnt.clip(1)
 idx=[i for i in np.argsort(q,kind='stable') if cnt[i]>0]
 i=idx[(len(idx)-1)//2]
 allr.append(dict(dataset=ds,n=len(idx),id=str(ids[i]),rank=[(str(ids[l]),int(cnt[l]),float(q[l])) for l in idx]))
 mats.append(dict(datasets=ds,ids=ids[i],x=x[i],y=y[i],j=j[i],jshift=js[i],d=d[i],dshift=ds1[i]))
Path('tables/medians.json').write_text(json.dumps(allr))
np.savez_compressed('cases_shift.npz',**{k:np.stack([m[k] for m in mats]) for k in mats[0]})
from pathlib import Path
import numpy as np,csv,json,hashlib
from shiftstats import describe
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=Path('independent/road.npz');meta=read(p.with_suffix('.json'))
assert sha(p)==meta['sha']
with np.load(p) as f:ids,y=f['ids'],f['y']
assert [hashlib.sha256(a.tobytes()).hexdigest() for a in y]==[r['y'] for r in meta['manifest']]
sel=read(Path('independent/overlap.json'))['ids']
y=y[[ids.tolist().index(s) for s in sel]]
non=y.any((1,2))
models=[];rows=[]
for f in sorted(Path('road_preds').glob('*.json')):
 r=read(f);p=f.with_suffix('.npz');assert sha(p)==r['pred']
 with np.load(p) as z:
  assert z['ids'].tolist()==sel
  a=z['prob']
 assert a.shape==y.shape and 0<=a.min()<=a.max()<=1
 v=describe(a,y)
 lev,c=np.unique(a[y],return_counts=True);tp=c[::-1].cumsum()[::-1]
 ap=np.dot(c.astype('d'),tp/(a.size-np.searchsorted(np.sort(a.ravel()),lev)))/tp[0]
 keys={k:r[k] for k in ('source','arm','seed')}
 for i,id in enumerate(sel):rows.append(dict(keys,image=id,**{k:m[i] for k,m in v.items()}))
 t=v['TP'].sum()
 models.append(dict(keys,n=len(a),nonempty=int(non.sum()),F1=v['F1'].mean(),nonemptyF1=v['F1'][non].mean(),empty_correct=(v['pred_area'][~non]==0).mean(),empty_FPR=(v['pred_area'][~non]/(224**2)).mean(),AP=ap,clDice=v['clDice'].mean(),P=t/max(1,t+v['FP'].sum()),R=t/max(1,t+v['FN'].sum())))
print(len(models),len(rows))
assert len(models)==len(set((m['source'],m['arm'],m['seed']) for m in models))==45
for name,data in [('models',models),('images',rows)]:
 with open('tables/road_'+name+'.csv','w') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)

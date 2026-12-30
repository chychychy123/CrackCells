"""Directional alignment, post hoc. Reuse all registered offsets, test images and operating points.
Models are paired within the two original seed blocks. Images recur across blocks.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True,type=Path)
save=ap.parse_args().out
save.mkdir(parents=True,exist_ok=False)
read=lambda p: list(csv.DictReader(p.open(encoding='utf-8-sig')))
src=P/'review17/phase_ci'
receipt=json.loads((src/'receipt.json').read_text())
summary=read(P/'checks/imagephase/results/summary.csv')
pooled=read(P/'review17/phase/phase_paired.csv')
imgfile=read(P/'checks/imagephase/results/images.csv')
def min_hit(c):return c[...,0]<np.min(c[...,1:],axis=-1)
def max_hit(c):return c[...,0]>np.max(c[...,1:],axis=-1)
rows=[];hits=[]
for ds,n in [('DeepCrack',237),('CrackForest',24),('CrackTree260',50)]:
 f=src/(ds+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt[f.name]
 with np.load(f,allow_pickle=False) as z:
  denom=z['den'].astype(float)
  assert denom.shape==(n,16,3,2) and denom.min()>0
  for pair,a,b in [('JP','In','Aux'),('LB','Local','U'),('PB','Aux','U'),('JB','In','U')]:
   diff=100*(z[a].astype(float)-z[b].astype(float))
   assert np.all(diff.sum(-1)==diff[:,:,:1].sum(-1))
   h=(diff/denom)
   h=(h[...,0]-h[...,1]).mean(-1)
   assert h.shape==(6,n,16)
   refs=[r for r in imgfile if r['ds']==ds and r['pair']==pair]
   assert all(str(z['ids'][i])==r['id'] for i,r in enumerate(refs))
   np.testing.assert_allclose(h.mean(0),[[float(r[f'C{j//4}{j%4}']) for j in range(16)] for r in refs],rtol=0,atol=1e-10)
   d=denom.sum(0); w=d.sum(-1)/d.sum((-1,-2))[:,None]
   rate=diff.sum(1)/d
   C=((rate[...,0]-rate[...,1])*w).sum(-1)
   k=sorted([r for r in pooled if r['ds']==ds and r['comparison']==a+'-'+b],key=lambda v:(v['seed'],v['r'],v['c']))
   np.testing.assert_allclose(C.ravel(),[float(r['contrast_pp']) for r in k],rtol=0,atol=1e-10)
   first,second,all6=h[:3].mean(0),h[3:].mean(0),h.mean(0)
   m1,m2,m6=map(min_hit,(first,second,all6))
   assert m6.sum()==int(next(r['wins_img'] for r in summary if r['ds']==ds and r['pair']==pair))
   assert not (m1&m2&~m6).any()
   rows.append(dict(dataset=ds,pair=pair,images=n,min_initial=m1.sum(),min_additional=m2.sum(),min_both=(m1&m2).sum(),min_all6=m6.sum(),max_all6=max_hit(all6).sum(),min_seeds_pooled=min_hit(C).sum(),max_seeds_pooled=max_hit(C).sum()))
   for name,u,v in zip(z['ids'],first,second):
    hits.append(dict(dataset=ds,pair=pair,image=name,initial_min=int(min_hit(u)),additional_min=int(min_hit(v)),initial_margin_pp=np.min(u[1:])-u[0],additional_margin_pp=np.min(v[1:])-v[0]))
for name,records in [('cohorts',rows),('images',hits)]:
 with (save/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
  out=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n');out.writeheader();out.writerows(records)
for pair in ('JP','LB','PB','JB'):
 print(pair, {k:int(sum(q[k] for q in rows if q['pair']==pair)) for k in rows[0] if k not in ['pair','dataset']})


"""Post hoc two-axis check. Rebuild C from unrounded archived counts.
Fixed strata, fixed matched-recall cutoffs, three datasets, all four contrasts.
The same crossed resamples as spatial_ci.py check the reported mean-grid gap.
No input images, weights, training, thresholds or search over offsets.
"""
from pathlib import Path
import csv, json, argparse, hashlib, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
root=Path(__file__).resolve().parents[2]/"review17"/"phase_ci"
receipt=json.loads((root/"receipt.json").read_text())
with (root/"gap_ci.csv").open(encoding='utf-8-sig') as fh:checks={(r['ds'],r['contrast']):r for r in csv.DictReader(fh)}
def delta(v):
 m=v.reshape(-1,4,4)
 t=m[:,0,0]-m[:,1:,0].mean(1)-m[:,0,1:].mean(1)+m[:,1:,1:].mean((1,2))
 # independent check by double-centering the matrix
 u=m-m.mean(1,keepdims=True)-m.mean(2,keepdims=True)+m.mean((1,2),keepdims=True)
 np.testing.assert_allclose(t,16*u[:,0,0]/9,rtol=0,atol=1e-11)
 return t
def run(ds):
 f=root/(ds+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt[f.name]
 with np.load(f,allow_pickle=False) as z:
  den=z['den'].astype(float)
  n=len(den)
  w=den.sum((0,3))/den[:,0].sum()
  np.testing.assert_allclose(w.sum(1),1)
  rng=np.random.default_rng(20261217)
  x=rng.multinomial(6,np.ones(6)/6,size=10000)/6
  y=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
  for key,a,b in [('JP','In','Aux'),('LB','Local','U'),('PB','Aux','U'),('JB','In','U')]:
   diff=z[a].astype(float)-z[b].astype(float)
   def c(rate):return 100*((rate[...,0]-rate[...,1])*w).sum(-1)
   cs=c(diff.sum(1)/den.sum(0))
   boot=[]
   for k in range(0,10000,200):
    sx=x[k:k+200];iy=y[k:k+200]
    num=(sx[:,:,None]*iy[:,None,:]).reshape(len(sx),-1)@diff.reshape(6*n,-1)
    denom=iy@den.reshape(n,-1)
    boot.append(c((num/denom).reshape(-1,16,3,2)))
   arr=np.concatenate(boot)
   ref=checks[ds,a+'-'+b]
   np.testing.assert_allclose(np.percentile(arr[:,0]-arr[:,1:].mean(1),[2.5,97.5]),[float(ref['low']),float(ref['high'])],rtol=0,atol=1e-9)
   values=delta(cs);l,h=np.percentile(delta(arr),[2.5,97.5])
   row=dict(dataset=ds,contrast=key,mean_pp=f'{values.mean():.6f}',lo=f'{l:.6f}',hi=f'{h:.6f}',negative=int((values<0).sum()))
   row.update({f'seed_{1234+i}':f'{a:.6f}' for i,a in enumerate(values)})
   print(ds,key,row['mean_pp'],row['lo'],row['hi'],row['negative'])
   yield row
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--out',type=Path,required=True)
 args=ap.parse_args()
 args.out.mkdir(parents=True,exist_ok=False)
 rr=[r for ds in ['DeepCrack','CrackForest','CrackTree260'] for r in run(ds)]
 with (args.out/'two_axis.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rr[0].keys(),lineterminator='\n')
  w.writeheader();w.writerows(rr)

"""Descriptive phase contrasts. Operating points and distance standardization held fixed."""
import numpy as np
import json
from phase17 import read,sha,rows,table,partition,load_scores
from metrics17 import curve,analyze_curve
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
folder=H/'phase_ci';folder.mkdir()
ops={r['name']:r for r in rows(H/'phase/operating_points.csv')}
ref=rows(H/'phase/grid_gap_summary.csv')
out=[]; scores=[]
for ds in ('DeepCrack','CrackForest','CrackTree260'):
 m=read(R/'data/index.json')[ds]
 with np.load(R/'data'/(ds+'.npz')) as a:y=a['y'][m['test']].astype(bool)
 ids=[m['ids'][i] for i in m['test']]
 n=len(y)
 near,bins,N,w=partition(y)
 img=near//(224*224)
 cat=bins+6*img
 den=np.stack([np.bincount(b,minlength=n*6).reshape(n,3,2) for b in cat]).transpose(1,0,2,3)
 assert np.array_equal(den.sum(0),N)
 mask=y.copy();mask.ravel()[near]=bins[0]%2==0
 stats={k:[] for k in ['U','Aux','Local','In']}
 for seed in range(1234,1240):
    base=ops[ds+'_U_'+str(seed)]
    for arm in stats:
        row,p=load_scores(R,ds,seed,arm,ids,y,base)
        op=ops[row['name']]
        c=curve(p,y,mask)
        q=analyze_curve(c,int(base['target_tp']),int(base['fixed_fp']),n)
        assert int(q['FP_at_R'])==int(op['fp']) and q['score_at_R']==float(op['score_at_R'])
        at=p.ravel()[near]>=q['score_at_R']
        stats[arm].append(np.stack([np.bincount(b[at],minlength=n*6).reshape(n,3,2) for b in cat]).transpose(1,0,2,3))
        scores.append(dict(ds=ds,seed=seed,arm=arm,AP=q['AP'],Prec=q['P_at_R'],R=q['R_at_R'],near=at.sum()/n,far=(q['FP_at_R']-at.sum())/n))
 np.savez_compressed(folder/(ds+'.npz'),den=den,weights=w,ids=ids,**{k:np.stack(v) for k,v in stats.items()})
 g=np.random.default_rng(20261217)
 a=g.multinomial(6,np.ones(6)/6,size=10000).astype(float)/6
 b=g.multinomial(n,np.ones(n)/n,size=10000).astype(float)
 for i,j in [('In','Aux'),('Local','U'),('Aux','U'),('In','U')]:
    hist=np.stack(stats[i])-np.stack(stats[j])
    def compare(v):
        d=100*((v[...,0]-v[...,1])*w).sum(axis=-1)
        return d[...,0]-d[...,1:].mean(-1)
    gap=compare(hist.mean(0).sum(0)/N)
    assert abs(gap-next(float(t['grid_gap_pp']) for t in ref if t['ds']==ds and t['comparison']==i+'-'+j))<1e-8
    v=[]
    for k in range(0,len(a),200):
        chunk=a[k:k+200]; draw=b[k:k+200]
        cnt=(chunk[:,:,None]*draw[:,None,:]).reshape(len(chunk),-1)@hist.reshape(6*n,-1)
        tot=draw@den.reshape(n,-1)
        assert tot.min()>0
        v.append(compare((cnt/tot).reshape(-1,16,3,2)))
    low,high=np.percentile(np.concatenate(v),[2.5,97.5])
    out.append(dict(ds=ds,contrast=i+'-'+j,mean=gap,low=low,high=high))
 print(ds,'complete',flush=True)
table(folder/'gap_ci.csv',out);table(folder/'score.csv',scores)
(folder/'receipt.json').write_text(json.dumps({f.name:sha(f) for f in list(folder.iterdir())+[Path(__file__),H/'metrics17.py',H/'phase17.py']}))

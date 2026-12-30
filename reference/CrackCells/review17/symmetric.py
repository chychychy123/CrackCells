"""Within-trace opposite-pixel comparison. Saved scores, no network or inference."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
from phase17 import read,rows,table,load_scores,occupancy,sha
import numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;out=H/'opposite';out.mkdir()
ops={r['name']:r for r in rows(H/'phase/operating_points.csv')}
raw=[];score=[];summary=[];allpairs=[]
for ds in ('DeepCrack','CrackForest','CrackTree260'):
 m=read(R/'data/index.json')[ds]
 ids=[m['ids'][i] for i in m['test']]
 assert sha(R/'data'/(ds+'.npz'))==m['cache_sha']
 with np.load(R/'data'/(ds+'.npz')) as src:y=src['y'][m['test']].astype(bool)
 n=len(y);i,r,c=np.nonzero(y)
 mask=occupancy(y,0,0)
 pairs=[]
 for dr,dc in [(0,1),(1,0)]:
    idx=(r>=dr)&(c>=dc)&(r<224-dr)&(c<224-dc)
    im,rr,cc=i[idx],r[idx],c[idx]
    a=(im,rr-dr,cc-dc);b=(im,rr+dr,cc+dc)
    ok=(~y[a])&(~y[b])&(mask[a]^mask[b])
    first=mask[a][ok]
    sign=np.where(first,1,-1)
    v=np.column_stack([im[ok],rr[ok],cc[ok],rr[ok]-dr*sign,cc[ok]-dc*sign,rr[ok]+dr*sign,cc[ok]+dc*sign,first,np.full(len(sign),dr)])
    pairs.append(v)
 pairs=np.concatenate(pairs)
 im,rr,cc,u,v,a,b,first,vert=pairs.T
 assert mask[im,u,v].all() and not mask[im,a,b].any()
 assert y[im,rr,cc].all() and not (y[im,u,v]|y[im,a,b]).any()
 assert np.all(u+a==2*rr) and np.all(v+b==2*cc) and np.all(abs(u-rr)+abs(v-cc)==1)
 counts=np.bincount(im,minlength=n)
 allpairs.append(dict(ds=ds,total=len(im),images=n,eligible=int((counts>0).sum()),horizontal=int((vert==0).sum()),vertical=int(vert.sum())))
 print(allpairs[-1],flush=True)
 keep=counts>0; tr={}
 for seed in range(1234,1240):
    base=ops[ds+'_U_'+str(seed)]
    for arm in ['U','Aux','Local','In']:
        meta,p=load_scores(R,ds,seed,arm,ids,y,base)
        cutoff=float(ops[meta['name']]['score_at_R'])
        pin=p[im,u,v];pout=p[im,a,b];pc=p[im,rr,cc]
        def avg(x):return np.bincount(im,weights=x,minlength=n)[keep]/counts[keep]
        val=np.column_stack([avg(pin>=cutoff),avg(pout>=cutoff),avg((pin>pout)+.5*(pin==pout)),avg((pin>pc)+.5*(pin==pc)),avg((pout>pc)+.5*(pout==pc)),avg(pin>.5),avg(pout>.5)])
        tr[seed,arm]=val
        for j,k in enumerate(np.where(keep)[0]):
            raw.append(dict(ds=ds,seed=seed,arm=arm,id=ids[k],pairs=int(counts[k]),inside=val[j,0],outside=val[j,1],greater=val[j,2],err_in=val[j,3],err_out=val[j,4],fixed_in=val[j,5],fixed_out=val[j,6]))
 np.savez_compressed(out/(ds+'.npz'),pairs=pairs,ids=np.array(ids),counts=counts)
 N=keep.sum();rng=np.random.default_rng(20261217)
 aa=rng.multinomial(6,np.ones(6)/6,size=10000)/6
 bb=rng.multinomial(N,np.ones(N)/N,size=10000)/N
 for j,k in [('In','Aux'),('Local','U'),('Aux','U'),('In','U')]:
    delta=100*np.stack([tr[s,j]-tr[s,k] for s in range(1234,1240)])
    for stat,X in zip(['inside','outside','gap','score_order','center_order','fixed_gap'],[delta[:,:,0],delta[:,:,1],delta[:,:,0]-delta[:,:,1],delta[:,:,2],delta[:,:,3]-delta[:,:,4],delta[:,:,5]-delta[:,:,6]]):
        bs=((aa@X)*bb).sum(1)
        lo,hi=np.percentile(bs,[2.5,97.5])
        summary.append(dict(ds=ds,contrast=j+'-'+k,metric=stat,mean=X.mean(),sd=X.mean(1).std(ddof=1),low=lo,high=hi,neg=int((X.mean(1)<0).sum())))
table(out/'image.csv',raw);table(out/'summary.csv',summary);table(out/'pairs.csv',allpairs)
(out/'receipt.json').write_text(__import__('json').dumps({f.name:sha(f) for f in list(out.iterdir())+[Path(__file__),H/'phase17.py']},indent=2))

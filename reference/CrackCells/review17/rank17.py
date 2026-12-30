"""Post-hoc threshold-free comparison. No new inference."""
from pathlib import Path
import numpy as np
from phase17 import partition,read,sha,rows,table,load_scores
import phase17 as ph
import time,json
H=Path(__file__).resolve().parent
R=H.parent
out=H/'rank'
out.mkdir()
from phase17 import check, CODES
def load_long(root,ds,seed,arm,ids,y,baseline):
    name=f"{ds}_{arm}_{seed}"
    family="long" if arm=="U" else "duration"
    run=root/family/"runs"/name
    plan=read(root/family/"protocol.json")
    check(plan["variants"][arm]==[0,CODES[arm]] and plan["steps"]==1440 and seed in plan["seeds"],name+" protocol")
    sel=read(run/"selection.json")
    frozen_file=root/family/"selection_frozen.json"
    check(sel==read(frozen_file)[name] and sel["steps"]==1440,name+" frozen selection")
    check(all(sel[k]==baseline[k] for k in ("order","common")),name+" pairing")
    test=read(run/"test.json")
    idx=read(run/"clean/index.json")
    check(test["name"]==name and test["n"]==len(ids) and test["best_sha"]==sel["best_sha"] and
          test["clean"]==idx["macro_F1"],name+" test binding")
    file=run/"clean/pred.npz"
    check(sha(file)==idx["files"]["pred.npz"],name+" score hash")
    with np.load(file,allow_pickle=False) as v:
        check(v["ids"].tolist()==ids,name+" ID order")
        p,ct=v["prob"],v["counts"]
    check(p.dtype==np.float32 and p.shape==y.shape and np.isfinite(p).all() and
          p.min()>=0 and p.max()<=1,name+" probabilities")
    a=p>.5
    counts=np.stack([np.count_nonzero(mask,axis=(1,2)) for mask in (a&y,a&~y,~a&y,~a&~y)],axis=1)
    check(np.array_equal(ct,counts),name+" counts at p>0.5")
    tp,fp,fn,_=ct.T
    check(abs(float(np.mean(2*tp/(2*tp+fp+fn)))-test["clean"])<1e-12,name+" macro F1")
    return dict(name=name,src=file.relative_to(root).as_posix(),order=sel["order"],common=sel["common"],
                best_step=sel["best_step"],best_sha=sel["best_sha"],pred_sha=idx["files"]["pred.npz"],
                selection_frozen_sha=sha(frozen_file),fixed_tp=int(tp.sum()),fixed_fp=int(fp.sum())),p

def test(ds,steps):
    dsinfo=read(R/'data/index.json')[ds]
    ids=[dsinfo["ids"][i] for i in dsinfo["test"]]
    fn=R/'data'/(ds+'.npz')
    assert sha(fn)==dsinfo['cache_sha']
    with np.load(fn) as a:y=a['y'][dsinfo['test']].astype(bool)
    loc,bins,N,w=partition(y)
    img=loc//(224*224)
    for seed in range(1234,1240 if steps==720 else 1237):
        baseline=read(R/('res18' if steps==720 and seed<1237 else 'newseeds' if steps==720 else 'long')/'runs'/(ds+'_U_'+str(seed))/'selection.json')
        armstats={}
        for arm in ('U','Aux','Local','In'):
            loader=load_long if steps==1440 else load_scores
            provenance,p=loader(R,ds,seed,arm,ids,y,baseline)
            err=np.empty(len(loc))
            for i in range(len(y)):
                x=np.sort(p[i,y[i]])
                left,right=np.searchsorted(img,[i,i+1]);v=p.ravel()[loc[left:right]]
                err[left:right]=.5*(np.searchsorted(x,v,'left')+np.searchsorted(x,v,'right'))/len(x)
            sums=np.array([np.bincount(b,weights=err,minlength=6).reshape(3,2) for b in bins])
            assert np.allclose(sums.sum(axis=(1,2)),err.sum(),atol=1e-7)
            ee=(sums/N*w[None,:,None]).sum(axis=1)
            armstats[arm]=ee[:,0]-ee[:,1]
            for j,a in enumerate(ee):
                raw.append(dict(ds=ds,steps=steps,seed=seed,arm=arm,r=j//4,c=j%4,near_error=err.mean(),occupied=a[0],empty=a[1],prediction=provenance['pred_sha']))
        for a,b in (('In','Aux'),('In','U'),('Aux','U'),('Local','U')):
            c=100*(armstats[a]-armstats[b])
            diffs.append(dict(ds=ds,steps=steps,seed=seed,contrast=a+'-'+b,orig=c[0],others=c[1:].mean(),gap=c[0]-c[1:].mean(),is_min=int(c[0]<c[1:].min())))
        print(ds,steps,seed,flush=True)
raw=[];diffs=[]
for d in ('DeepCrack','CrackForest','CrackTree260'):test(d,720)
test('CrackTree260',1440)
table(out/'rates.csv',raw);table(out/'contrasts.csv',diffs)
assert len(raw)==1344 and len(diffs)==84
(out/'receipt.json').write_text(json.dumps({i.name:sha(i) for i in [Path(__file__),H/'phase17.py',out/'rates.csv',out/'contrasts.csv']}))

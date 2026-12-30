"""Post hoc image resampling of the 4x4 location test at fixed seed and cutoff.

Run python icme_boot/location.py [CrackCells/halfcell] from the source root.
Only the archived validation sufficient statistics are used.
"""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/'CrackCells'/'halfcell'
DS={'DeepCrack':60,'CrackForest':19,'CrackTree260':42}
LABELS={'DeepCrack':'Deep','CrackForest':'CFD','CrackTree260':'Tree'}
METRICS=('T','R')
SEEDS=(1240,1241,1242)
ORIGINS=(0,2)
R=10000
RNG=20261220
MANIFEST=json.loads((ROOT/'rank_sha.json').read_text(encoding='utf-8-sig'))
CHECKS=dict(source_sha256={},rng=RNG,draws=R,seeds=SEEDS,numpy=np.__version__,
            units='percentage points',image_counts=DS,draw_weights_sha256={},
            margin='minimum over 15 alternatives minus prescribed contrast',
            recovery='positive margin, ties count as failures',
            pooled_max_error_pp=0.,bootstrap_ratio_max_error_pp=0.)
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(data):return hashlib.sha256(data).hexdigest()
def checked(name):
    key='results_r1_ranks/'+name
    path=ROOT/key
    val=sha(path.read_bytes())
    require(val==MANIFEST[key],key)
    CHECKS['source_sha256'][key]=val
    return path
def csv_out(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def weights(n):
    rng=np.random.default_rng(RNG)
    # Discard the seed draws to recover the exact image lists of analyze_r1.py.
    # Each seed is analyzed separately. No random seed multiplicities enter.
    rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=R)
    return rng.multinomial(n,np.full(n,1/n),size=R).astype(np.float64)
def ratio(x,y,w):
    rates=x/y
    return 100*((rates[...,0]-rates[...,1])@w)
def gap(x,idx):
    other=np.arange(16)!=idx
    sub=x[...,other]
    j=np.arange(16)[other][sub.argmin(axis=-1)]
    return sub.min(axis=-1)-x[...,idx],j
def summary(rows,ds,metric):
    q=[r for r in rows if r['metric']==metric and (ds=='all' or r['dataset']==ds)]
    margin=np.array([r['margin_pp'] for r in q])
    recovery=np.array([r['n_recovered'] for r in q])/R
    return dict(dataset=ds,metric=metric,trials=len(q),positive=int((margin>0).sum()),
                margin_min_pp=margin.min(),margin_median_pp=np.median(margin),
                margin_max_pp=margin.max(),recovery_min=recovery.min(),
                recovery_median=np.median(recovery),recovery_mean=recovery.mean(),
                recovery_max=recovery.max(),strict_all_draws=int((recovery==1).sum()))
def main():
    with checked('effects.csv').open(encoding='utf-8-sig',newline='') as f:
        old={(r['dataset'],int(r['seed']),r['metric'],int(r['origin'])):r for r in csv.DictReader(f)}
    require(len(old)==36,'reference data')
    results=[]; surfaces=[]; comp=[]
    for ds,n in DS.items():
        wx=weights(n)
        CHECKS['draw_weights_sha256'][ds]=sha(wx.astype('<i8').tobytes())
        with np.load(checked(ds+'.npz'),allow_pickle=False) as z:
            pop=z['pop'].astype(float); w=z['freq']
            require(pop.shape==(n,16,3,2) and len(set(z['ids'].tolist()))==n,ds)
            require(pop.min()>0 and np.all(pop.sum(-1)==pop[:,:1].sum(-1)),ds)
            np.testing.assert_allclose(pop[:,0].sum((0,2))/pop[:,0].sum(),w,atol=1e-14,rtol=0)
            den=(wx@pop.reshape(n,-1)).reshape(R,16,3,2)
            require(np.all(den>0),'empty bootstrap bin')
            for metric in METRICS:
                for seed in SEEDS:
                    for a in ORIGINS:
                        idx=a*5
                        key=dict(dataset=ds,metric=metric,seed=seed,origin=a)
                        J,D=(z[f'{metric}{arm}{a}_{seed}'].astype(float) for arm in 'JD')
                        for x in (J,D):
                            require(np.all((x>=0)&(x<=pop+1e-8)),key)
                            np.testing.assert_allclose(x.sum(-1)-x[:,:1].sum(-1),0,rtol=0,atol=1e-7)
                        delta=J-D
                        c=ratio(delta.sum(0),pop.sum(0),w)
                        orig=old[ds,seed,metric,a]
                        ref=np.array([float(orig[f'C{j}']) for j in range(16)])
                        dev=float(np.max(np.abs(c-ref)))
                        CHECKS['pooled_max_error_pp']=max(CHECKS['pooled_max_error_pp'],dev)
                        require(dev<1e-10,key)
                        margin,runner=gap(c,idx)
                        require(int(margin>0)==int(orig['strict']),key)
                        numer=(wx@delta.reshape(n,-1)).reshape(R,16,3,2)
                        cv=ratio(numer,den,w)
                        # Recompute three resamples using expanded image lists.
                        for k in (0,4999,9999):
                            ii=np.repeat(np.arange(n),wx[k].astype(int))
                            test=ratio(J[ii].sum(0)-D[ii].sum(0),pop[ii].sum(0),w)
                            dev=float(np.max(np.abs(cv[k]-test)))
                            CHECKS['bootstrap_ratio_max_error_pp']=max(CHECKS['bootstrap_ratio_max_error_pp'],dev)
                            require(dev<1e-10,key)
                        mg,runner_draw=gap(cv,idx)
                        low,high=np.quantile(mg,[.025,.975])
                        nwin=int((mg>0).sum())
                        require(nwin==int((cv.argmin(1)==idx).sum()) or np.any(mg==0),key)
                        results.append(dict(**key,next_row=int(runner//4),next_col=int(runner%4),
                                      trained_pp=c[idx],next_pp=c[runner],margin_pp=margin,
                                      margin_lo_pp=low,margin_hi_pp=high,n_recovered=nwin,
                                      tied=int((mg==0).sum()),draws=R,recovery=nwin/R))
                        surfaces.append(dict(**key,**{f'C{j}':v for j,v in enumerate(c)}))
                        for j in range(16):
                            comp.append(dict(**key,offset_row=j//4,offset_col=j%4,
                                     n_strict_min=int((cv[:,j]<np.delete(cv,j,axis=1).min(1)).sum()),
                                     n_nearest_alternative=int((runner_draw==j).sum())))
    grouped=[summary(results,d,m)for d in list(DS)+['all'] for m in METRICS]
    csv_out('location_trials.csv',results)
    csv_out('location_summary.csv',grouped)
    csv_out('location_surfaces.csv',surfaces)
    csv_out('location_offsets.csv',comp)
    (HERE/'checks.json').write_text(json.dumps(CHECKS,indent=2)+'\n',encoding='utf-8')
    for g in grouped:print(g['dataset'],g['metric'],g['positive'],g['trials'],
       ' '.join(f'{g[f]:.7f}' for f in ('margin_min_pp','margin_median_pp','margin_max_pp',
       'recovery_min','recovery_median','recovery_mean','recovery_max')),g['strict_all_draws'])
    for m in METRICS:
        for name in ('margin_pp','recovery'):
            print('min',m,name,min((r for r in results if r['metric']==m),key=lambda r:r[name]))
    print('ties',sum(q['tied']for q in results))
if __name__=='__main__':main()


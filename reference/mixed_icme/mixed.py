"""Post hoc weighted validation analysis. Python 3.10+ with NumPy, no inference."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/'CrackCells'/'halfcell'
HASHES = json.loads((ROOT/'rank_sha.json').read_text(encoding='utf-8-sig'))
HASH = {}
SETS = {'DeepCrack':60,'CrackForest':19,'CrackTree260':42}
SEEDS = (1240,1241,1242)
NBOOT, RNG = 10000,20261220
ORIGINS = (0,2)
def require(cond,label):
    if not cond: raise ValueError(label)
def checked(name):
    key='results_r1_ranks/'+name
    p=ROOT/key
    HASH[key]=hashlib.sha256(p.read_bytes()).hexdigest()
    require(HASH[key]==HASHES[key],key)
    return p
def output(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
def crossed(n):
    # Same seed×image resampling as within_image.py, reset once per dataset.
    rng=np.random.default_rng(RNG)
    k=len(SEEDS)
    ss=rng.multinomial(k,np.full(k,1/k),size=NBOOT)
    ii=rng.multinomial(n,np.full(n,1/n),size=NBOOT)
    return (ss[:,:,None]*ii[:,None,:]).reshape(NBOOT,k*n)/(k*n)
def check_midrank():
    # Tie-aware threshold integration convention used by offline_grid.py.
    pos=np.array([0.,.25,.25,.5,1.])
    neg=np.array([0.,.125,.25,.5,.75,1.])
    rank=(np.searchsorted(pos,neg,'left')+np.searchsorted(pos,neg,'right'))/(2*len(pos))
    integral=((neg[:,None]>pos)+0.5*(neg[:,None]==pos)).mean(1)
    np.testing.assert_array_equal(rank,integral)
    require(np.all(np.diff(rank)>0),'rank sign')
    return {'positive':pos.tolist(),'negative':neg.tolist(),'midrank':rank.tolist()}
with checked('effects.csv').open(encoding='utf-8-sig',newline='') as f:
    legacy={(r['dataset'],r['metric'],int(r['seed']),int(r['origin'])):
            [float(r[f'C{i}']) for i in range(16)] for r in csv.DictReader(f)}
summary=[]; by_origin=[]; per_image=[]; counts={}
audit=dict(midrank_sign_unit_check=check_midrank(),seeds=SEEDS,rng=RNG,draws=NBOOT,
           numpy=np.__version__,sha256=HASH,covariance_max_pp=0.,pooled_max_pp=0.,
           validation=counts,parents='results_r1_ranks',units='percentage points')
for ds,n in SETS.items():
    draws=crossed(n)
    with np.load(checked(ds+'.npz'),allow_pickle=False) as z:
        ids=z['ids'].tolist();pop=z['pop'].astype(np.float64)
        require(len(set(ids))==len(ids)==n and pop.shape==(n,16,3,2),ds)
        require(np.all(pop>0) and np.all(pop.sum(-1)==pop[:,:1].sum(-1)),ds)
        occ,empty=pop[...,0],pop[...,1]
        total=occ+empty
        pi=occ/total
        mix=occ*empty/total
        counts[ds]=dict(ids=ids,min_cell_count=int(pop.min()),max_cell_count=int(pop.max()),
                        min_sum_of_mix_weights=float(mix.sum(-1).min()))
        for metric in ('T','R'):
            c=np.empty((2,len(SEEDS),n,16))
            for u,origin in enumerate(ORIGINS):
                idx=5*origin
                for s,seed in enumerate(SEEDS):
                    j,d=(z[f'{metric}{arm}{origin}_{seed}'].astype(np.float64) for arm in 'JD')
                    for side in (j,d):
                        require(side.shape==pop.shape and np.all((side>=0)&(side<=pop)),(ds,metric))
                        np.testing.assert_allclose(side.sum(-1)-side[:,:1].sum(-1),0,atol=1e-7)
                    delta=j-d
                    pooled=delta.sum(0)/pop.sum(0)
                    old=100*((pooled[...,0]-pooled[...,1])@z['freq'])
                    ref=legacy[ds,metric,seed,origin]
                    audit['pooled_max_pp']=max(audit['pooled_max_pp'],float(np.max(abs(old-ref))))
                    np.testing.assert_allclose(old,ref,atol=1e-10,rtol=0)
                    # Formula 1. Weighted occupied-minus-empty differences of J-D.
                    rates=delta/pop
                    weighted=100*((rates[...,0]-rates[...,1])*mix).sum(-1)/mix.sum(-1)
                    # Formula 2. Direct centered inner product and squared norm.
                    # m-pi equals 1-pi on occupied and -pi on empty sites.
                    numerator=(delta[...,0]-pi*delta.sum(-1)).sum(-1)
                    denominator=(occ*(1-pi)**2+empty*pi**2).sum(-1)
                    centered=100*numerator/denominator
                    audit['covariance_max_pp']=max(audit['covariance_max_pp'],
                                                  float(np.max(abs(weighted-centered))))
                    np.testing.assert_allclose(weighted,centered,atol=1e-10,rtol=0)
                    c[u,s]=weighted
                    means=weighted.mean(0)
                    best=int(means.argmin())
                    margin=float(np.delete(means,idx).min()-means[idx])
                    label=dict(dataset=ds,metric=metric,seed=seed,origin=origin)
                    by_origin.append(dict(**label,minimum_row=best//4,minimum_col=best%4,
                                    strict=int(margin>0),margin_pp=margin,
                                    **{f'C{q}':v for q,v in enumerate(means)}))
                    per_image.extend(dict(**label,image=ids[i],
                                     **{f'C{q}':v for q,v in enumerate(row)})
                                     for i,row in enumerate(weighted))
            g0=c[0,:,:,0]-c[0,:,:,10]
            g2=c[1,:,:,10]-c[1,:,:,0]
            values=np.stack((g0,g2,.5*(g0+g2)),axis=-1)
            by_seed=values.mean(1)
            lo,hi=np.quantile(draws@values.reshape(-1,3),[.025,.975],axis=0)
            strict=sum(r['strict'] for r in by_origin if r['dataset']==ds and r['metric']==metric)
            rec=dict(dataset=ds,metric=metric,images=n,strict=strict,trials=6)
            for a,k in enumerate(('G0','G2','H')):
                rec[k]=by_seed[:,a].mean();rec[k+'_lo']=lo[a];rec[k+'_hi']=hi[a]
                rec.update({k+'_'+str(seed):by_seed[s,a] for s,seed in enumerate(SEEDS)})
            print(ds,metric,strict,' '.join(f'{rec[k]:.6f}' for k in
                  ('G0','G2','H','H_lo','H_hi','H_1240','H_1241','H_1242')))
            summary.append(rec)
output('mixed.csv',summary)
output('mixed_origins.csv',by_origin)
output('mixed_images.csv',per_image)
audit['strict']={k:sum(r['strict'] for r in summary if r['metric']==k) for k in 'TR'}
audit['trials_per_metric']=18
audit['scoring_offsets_per_trial']=16
print(audit['strict'],audit['covariance_max_pp'],audit['pooled_max_pp'])
(HERE/'checks.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')


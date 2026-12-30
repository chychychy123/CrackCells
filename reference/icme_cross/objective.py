"""Post hoc validation objective test. Run python icme_cross/objective.py.

Arguments (optional): path to halfcell, then analysis directory containing
effects.csv and manifest.csv. Requires NumPy, no image reading or inference.
Writes only objective_* result files and objective.tex in the analysis directory.
Units are loss in nats (including the 1/2 coefficient) and nats per unit radius.
"""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/'CrackCells'/'halfcell'
DEST=Path(sys.argv[2]) if len(sys.argv)>2 else HERE
DATA={'DeepCrack':60,'CrackForest':19,'CrackTree260':42}
NAMES={'DeepCrack':'Deep','CrackForest':'CFD','CrackTree260':'Tree'}
SEEDS=(1240,1241,1242)
ARMS=('J0','D0','J2','D2')
DRAWS,RNG=10000,20261220
def check(x,msg):
    if not x: raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readjson(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def out(name,r):
    with (DEST/('objective_'+name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(r[0]),lineterminator='\n')
        w.writeheader();w.writerows(r)
def boot(n):
    # Reuse within-image and band-weighted validation draws from mixed.py.
    rng=np.random.default_rng(RNG)
    k=len(SEEDS)
    s=rng.multinomial(k,np.full(k,1/k),size=DRAWS)
    im=rng.multinomial(n,np.full(n,1/n),size=DRAWS)
    return (s[:,:,None]*im[:,None,:]).reshape(DRAWS,k*n)/(k*n)
def mathtex(n):
    return f'{n:.4f}'
def write_tex(res,numcap,total,macro):
    # Table scales the raw loss by 1000. Each displayed interval applies only to the paired difference.
    lines=[r'\subsection{Evaluating both objectives at the same prediction}',
           r'\label{sec:paired-objective}',
           r'For each validation mask and training origin $a$, let',
           r'\begin{equation*}',
           r' \Delta_a(f)=\frac{1}{2M_a}\sum_{d=1}^3\sum_{i\in B_d}',
           r' (m_{ai}-\pi_d)\min\{-\log(1-p_i^f),8\}.',
           r'\end{equation*}',
           r'This is the capped local loss under Joint weights minus the corresponding loss under Distance weights. All shared terms cancel. The eight-nat cap handles sigmoid saturation and affected '+f'{numcap:,} of {total:,}'+r' nearby negative evaluations across 36 validation runs.',
           '',r'\begin{center}',r'\footnotesize',r'\setlength{\tabcolsep}{1.4pt}',
           r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}',
           r'\toprule',
           r'Data & Origin & $f_J$ & $f_D$ & Difference [95\% interval] \\',
           r'\midrule']
    for k,r in enumerate(res):
        if k in (2,4):lines.append(r'\addlinespace[2pt]')
        source=NAMES[r['dataset']] if k%2==0 else ''
        origin='$(0,0)$' if r['origin']==0 else '$(2,2)$'
        nums=[f'{1000*r[q]:.2f}' for q in ['excess_J','excess_D','excess_delta','excess_lo','excess_hi']]
        l,rgt,d,lo,hi=nums
        lines.append(f'{source} & {origin} & '+'$'+l+'$ & $'+rgt+'$ & $'+d+r'\,['+lo+','+hi+r']$ \\')
    lines.extend([r'\bottomrule',r'\end{tabular*}',r'\end{center}',r'\noindent',
                  r'The table reports $\Delta_a$ and $\Delta_a(f_J)-\Delta_a(f_D)$ in millinats ($10^{-3}$ nats), including the local loss coefficient. Intervals use 10,000 crossed seed--image draws shared by both origins and predictors.'])
    norm=[mathtex(u['normalized_delta']) for u in res]
    count=sum(r['excess_negative_seeds'] for r in res)
    lines.extend(['',f'The difference was negative in {count} of 18 dataset--seed--origin comparisons and averaged $'+f'{1000*macro["excess_delta"]:.2f}$ millinats across the six rows. '+
                  r'Dividing $\Delta_a$ by the unit-cost radius $\sum_d b_d/(2M_a)$ before averaging gives paired differences of '+
                  ', '.join('$('+norm[j]+','+norm[j+1]+')$' for j in (0,2,4))+
                  r' on Deep, CFD and Tree, respectively, in the same origin order. This post hoc comparison measures held-out behavior at update 720. It does not assume that either fit achieved its training optimum.'])
    (DEST/'objective.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    orig=readjson(BASE/'sha.json');rank=readjson(BASE/'rank_sha.json')
    compare={r['name']:r for r in rows(DEST/'manifest.csv')}
    check(len(compare)==36,'36 fit receipts')
    rootcheck={'script_sha':sha(Path(__file__)),'inputs':{x:sha(DEST/x) for x in ('effects.csv','manifest.csv')},
               'receipts':{},'steps':720,'rng':RNG,'seed_image_draws':DRAWS,'seeds':SEEDS,
               'cap_nats':8,'numpy':np.__version__,'max_abs_radius_error':0.,
               'max_abs_normalization_error':0.,'datasets':{}}
    raw={}
    for row in rows(DEST/'effects.csv'):
        key=(row['dataset'],row['arm'],int(row['seed']),row['image'])
        check(key not in raw,('duplicate',key));raw[key]=row
    check(len(raw)==121*12,'expected 1452 image fits')
    summary=[];individual=[];counts=[]
    for ds,n in DATA.items():
        p='results_r1_ranks/'+ds+'.npz'
        check(sha(BASE/p)==rank[p],p)
        with np.load(BASE/p,allow_pickle=False) as z:
            ids=z['ids'].tolist();pop=z['pop'].astype(np.float64)
        check(len(set(ids))==len(ids)==n and pop.shape==(n,16,3,2) and pop.min()>0,ds)
        rootcheck['datasets'][ds]=dict(n=n,validation_stats_sha=rank[p],ids=ids)
        for seed in SEEDS:
            paired=set()
            for arm in ARMS:
                name=f'{ds}_{arm}_{seed}'
                c=compare[name]
                p=f'runs/{name}/complete.json'
                rootcheck['receipts'][p]=sha(BASE/p)
                check(rootcheck['receipts'][p]==orig[p],p)
                ref=readjson(BASE/p)
                check((ref['run'],ref['steps'],ref['ds'],ref['arm'],ref['seed'])==
                      (name,720,ds,arm,seed),p)
                check((ref['common'],ref['order'],ref['files']['pred.npz'],ref['files']['last.pt'])==
                      (c['init'],c['order'],c['validation'],c['weights']),('mismatch',name))
                paired.add((c['init'],c['order']))
            check(len(paired)==1,('unpaired',ds,seed))
        w=boot(n)
        for a in (0,2):
            v=pop[:,5*a]
            mass=(v[...,0]*v[...,1]/v.sum(-1)).sum(-1)
            cube=np.empty((2,3,n,6),float)
            for u,f in enumerate('JD'):
                for j,seed in enumerate(SEEDS):
                    for i,image in enumerate(ids):
                        rec=raw.pop((ds,f+str(a),seed,image))
                        vals=[float(rec[k]) for k in ('excess','normalized','unitradius','M','capped','neg')]
                        e,h,t,M,c,l=vals
                        check(np.isfinite(vals).all() and abs(h)<=8+1e-10 and 0<t<=0.5+1e-10 and
                              0<M<=224**2 and 0<=c<=l and all(y.is_integer() for y in (M,c,l)) and
                              l==v[i].sum() and M>=v[i,:,0].sum(),('geometry',ds,a,i))
                        rootcheck['max_abs_radius_error']=max(rootcheck['max_abs_radius_error'],abs(t-mass[i]/(2*M)))
                        rootcheck['max_abs_normalization_error']=max(rootcheck['max_abs_normalization_error'],abs(e/t-h))
                        cube[u,j,i]=vals
                    counts.append(dict(dataset=ds,arm=f+str(a),seed=seed,images=n,
                                  capped=int(cube[u,j,:,4].sum()),neg=int(cube[u,j,:,5].sum())))
            check((cube[:,:,:,2:4]==cube[:1,:1,:,2:4]).all(),('varies by model',ds,a))
            r=dict(dataset=ds,origin=a,images=n,mean_unit_radius=cube[0,0,:,2].mean())
            singles=[dict(dataset=ds,origin=a,seed=s) for s in SEEDS]
            for j,metric in enumerate(('excess','normalized')):
                x=cube[:,:,:,j]
                d=x[0]-x[1]
                lo,hi=np.quantile(w@d.ravel(),[.025,.975])
                r.update({metric+'_J':x[0].mean(),metric+'_D':x[1].mean(),metric+'_delta':d.mean(),
                          metric+'_lo':lo,metric+'_hi':hi,metric+'_negative_seeds':int((d.mean(1)<0).sum())})
                for idx,q in enumerate(singles):
                    q.update({metric+'_J':x[0,idx].mean(),metric+'_D':x[1,idx].mean(),
                              metric+'_delta':d[idx].mean()})
            summary.append(r);individual.extend(singles)
            print(ds,a,' '.join(f'{v:.8f}' for k,v in r.items() if k.startswith(('excess','normalized'))))
    check(not raw and rootcheck['max_abs_radius_error']<1e-10 and
          rootcheck['max_abs_normalization_error']<1e-10,'completeness/normalization')
    numcap=sum(r['capped'] for r in counts);total=sum(r['neg'] for r in counts)
    rootcheck.update(capped=numcap,negative_evaluations=total,
                     negative_both_origins=[ds for ds in DATA if all(r['excess_delta']<0 for r in summary if r['dataset']==ds)])
    print('cap',numcap,total,'negative for both',rootcheck['negative_both_origins'])
    out('summary',summary);out('seeds',individual);out('caps',counts)
    macro={k:float(np.mean([r[k] for r in summary])) for k in
           ('excess_J','excess_D','excess_delta','normalized_J','normalized_D','normalized_delta')}
    rootcheck.update(equal_dataset_origin_mean=macro,units='excess in nats with 1/2 loss coefficient, normalized in nats per unit-cost radius')
    print('equal-weight macro',macro)
    write_tex(summary,numcap,total,macro)
    (DEST/'objective_checks.json').write_text(json.dumps(rootcheck,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()


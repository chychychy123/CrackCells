"""Post hoc CPU-only validation analysis. No checkpoint, fitting or inference.

python schedule.py --root revision_strength/CrackCells --out new_output
Python >=3.9, NumPy. Refuses to overwrite a previous output directory.
"""
import argparse, csv, json, re
from pathlib import Path
from hashlib import sha256
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',required=True,type=Path)
parser.add_argument('--out',required=True,type=Path)
opt=parser.parse_args()
R=opt.root
out=opt.out
inputs={}
def source(file):
    f=R/file
    inputs[Path(file).as_posix()]=sha256(f.read_bytes()).hexdigest()
    return f
def load(file):
    return json.loads(source(file).read_text(encoding='utf-8-sig'))
def rows(file):
    with source(file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(file,table):
    with (out/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys(),lineterminator='\n');w.writeheader();w.writerows(table)
def obj(file,v):
    (out/file).write_bytes((json.dumps(v,indent=2,allow_nan=False,sort_keys=True)+'\n').encode())
def robust(x):
    x=np.asarray(x,float);assert np.all(np.isfinite(x)) and x.size>1
    loo=(x.sum()-x)/(x.size-1)
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)),median=float(np.median(x)),
                lo=float(x.min()),hi=float(x.max()),positive=int((x>0).sum()),
                negative=int((x<0).sum()),loo_min=float(loo.min()),loo_max=float(loo.max()))
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
def group(x):return x['net'],x['ds'],int(x['seed']),x['arm']
def valkey(x):return x['ds'],int(x['seed']),x['arm']
D=['DeepCrack','CrackForest','CrackTree260']
tag=dict(zip(D,['Deep','CFD','Tree']))
A={'U':'Base','Aux':'Presence','Local':'Localization','In':'Joint','S':'Product'}
reg={'support':'support_audit','res':'res18'}
configs=[('R18',d,720,range(1234,1240)) for d in D]+[('R18x2',D[-1],1440,range(1234,1237))]
fits={};hist={}
for x in rows('final/runs.csv'):
    k=group(x)
    if x['net'] not in ['R18','R18x2'] or x['arm'] not in A:continue
    assert k not in fits;fits[k]=x
for x in rows('final/curves.csv'):
    k=group(x)
    if k in fits:
        assert x['group']==fits[k]['group'];hist.setdefault(k,[]).append(x)
assert set(hist)==set(fits) and len(fits)==105
frozen={};lines=[];stats=[];paired=[]
for net,ds,steps,seeds in configs:
    for seed in seeds:
        keys=(net,ds,seed)
        fit={a:fits[keys+(a,)] for a in A}
        for field in ('common','order'):
            assert len({p[field] for p in fit.values()})==1 and re.fullmatch(r'[a-f0-9]{64}',fit['U'][field])
        check=np.arange(steps//24,steps+1,steps//24);v={}
        for a,x in fit.items():
            assert int(x['steps'])==steps
            t=x['group'];name=x['name']
            z=Path('stats')/t/'logs'/reg.get(t,t)
            if t not in frozen:frozen[t]=load(z/'selection_frozen.json')
            path=z/'runs'/name
            s=load(path/'selection.json')
            assert s==frozen[t][name]
            for field in ('common','order','initial_sha','best_sha','last_sha'):assert s[field]==x[field]
            with np.load(source(path/'order.npz'),allow_pickle=False) as f:
                order=f['order'];aug=f['dihedral']
                assert order.shape==aug.shape==(steps,16) and 0<=aug.min() and aug.max()<8
                assert sha256(order.tobytes()+aug.tobytes()).hexdigest()==x['order']
            h=[json.loads(l) for l in source(path/'history.jsonl').read_text('utf-8-sig').splitlines()]
            h2=sorted(hist[keys+(a,)],key=lambda q:int(q['step']))
            assert [int(q['step']) for q in h2]==[q['step'] for q in h]==check.tolist()
            v[a]=np.array([q['val'] for q in h]);assert 0<=v[a].min() and v[a].max()<=1
            close(v[a],np.array([float(q['val']) for q in h2]))
            close(v[a].max(),float(x['validation']))
            assert check[np.argmax(v[a])]==s['best_step']==int(x['best_step'])
            close(v[a].max(),s['validation'])
        paired.append(dict(ds=ds,steps=steps,seed=seed,common=fit['U']['common'],order=fit['U']['order'],
                           **{a+'_best_sha':fit[a]['best_sha'] for a in A}))
        for a,y in v.items():
            target=v['U'].max();hit=np.flatnonzero(y>=target)
            lines.append(dict(ds=ds,steps=steps,seed=seed,arm=a,mean24_pct=100*y.mean(),
                              diff_mean24_vs_base_pp=100*(y-v['U']).mean(),last_pct=100*y[-1],
                              diff_last_vs_base_pp=100*(y[-1]-v['U'][-1]),peak_pct=100*y.max(),
                              target_base_pct=100*target,peak_step=check[np.argmax(y)],reached=int(bool(len(hit))),
                              first_at_target=check[hit[0]] if len(hit) else ''))
    for a in A:
        ls=[x for x in lines if x['ds']==ds and x['steps']==steps and x['arm']==a]
        times=np.array([row['first_at_target'] or float('inf') for row in ls]);med=np.median(times)
        stats.append(dict(ds=ds,steps=steps,arm=a,mean24_pct=np.mean([x['mean24_pct'] for x in ls]),
                          reached=sum(x['reached'] for x in ls),median_first_at_target=med if np.isfinite(med) else '',
                          **robust([x['diff_mean24_vs_base_pp'] for x in ls])))
assert len(lines)==105 and len(paired)==21 and len(stats)==20
V=Path('review17/val17')
complete=load(V/'complete.json')
index=load('data/index.json')
vtable=rows(V/'val.csv');image=rows(V/'val_images.csv')
assert len(vtable)==54 and len(image)==5082
for f in ['val.csv','val_images.csv']:assert inputs[(V/f).as_posix()]==complete['sha'][f]
values={}
for x in image:
    y=values.setdefault(valkey(x)+(x['readout'],),{})
    assert x['id'] not in y
    y[x['id']]=float(x['f1'])
means={};spatial={};err=[]
for x in vtable:
    k=valkey(x);d,s,a=k;f=fits[('R18',)+k]
    assert a in ('In','S','U') and x['sha']==f['best_sha']
    close(float(x['saved_val']),float(f['validation']))
    assert k not in means
    ids=[index[d]['ids'][i] for i in index[d]['val']]
    means[k]={};spatial[k]={}
    for read in ['fine','hard','product'] if a!='U' else ['fine']:
        z=values[k+(read,)]
        assert set(z)==set(ids)
        objvals=np.array([z[j] for j in ids]);assert 0<=objvals.min() and objvals.max()<=1
        close(objvals.mean(),float(x[read]));means[k][read]=float(objvals.mean());spatial[k][read]=objvals
    err.append(abs(means[k]['product' if a=='S' else 'fine']-float(f['validation']))*100)
results=[];sums=[];items=[]
for d in D:
    ids=[index[d]['ids'][i] for i in index[d]['val']]
    for seed in range(1234,1240):
        metric={}
        for a,k in [('In','J'),('S','P')]:
            r=spatial[d,seed,a]
            metric[k+'_pixel_vs_product']=100*(r['fine']-r['product'])
            metric[k+'_hard_vs_product']=100*(r['hard']-r['product'])
        metric['interaction']=metric['J_pixel_vs_product']-metric['P_pixel_vs_product']
        results.append(dict(ds=d,seed=seed,**{k:x.mean() for k,x in metric.items()}))
        for i,item in enumerate(ids):items.append(dict(ds=d,seed=seed,id=item,**{k:x[i] for k,x in metric.items()}))
    for k in metric:
        sums.append(dict(ds=d,contrast=k,**robust([x[k] for x in results if x['ds']==d])))
assert len(results)==18 and len(items)==726
bands={'JP':[],'readout':[]}
for d in D:
    v=next(x for x in stats if x['ds']==d and x['arm']=='In' and x['steps']==720)
    p=next(x for x in stats if x['ds']==d and x['arm']=='U' and x['steps']==720)
    bands['JP'].append([tag[d],v['mean'],v['sd'],v['reached'],int(v['median_first_at_target']),int(p['median_first_at_target'])])
    vv=[next(x for x in sums if x['ds']==d and x['contrast']==c) for c in ('J_pixel_vs_product','P_pixel_vs_product','interaction')]
    bands['readout'].append([tag[d],vv[0]['mean'],vv[1]['mean'],vv[2]['mean'],vv[2]['median'],vv[2]['positive']])
table=r"""\begin{table}[!htbp]
\caption{Validation checks at 720 updates. Top: mean gain over 24 checks (Joint minus Base, points, seed SD), runs reaching their paired Base peak and median first steps. Bottom: pixel minus product readout for Joint ($J$) and Product ($P$) training. $I$ is their paired difference.}
\label{tab:trace}
\centering
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Data&Gain $\pm$ SD&Hit&Joint step&Base step\\\midrule
"""
for d,m,sd,h,j,b in bands['JP']:table+=r'%s&$%+.2f\pm%.2f$&%d/6&%d&%d\\'%(d,m,sd,h,j,b)+'\n'
table+=r"""\bottomrule
\end{tabular*}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Data&$\Delta_J$&$\Delta_P$&$I$&Median $I$&$I{>}0$\\\midrule
"""
for d,j,p,i,m,wins in bands['readout']:table+=r'%s&$%+.2f$&$%+.2f$&$%+.2f$&$%+.2f$&%d/6\\'%(d,j,p,i,m,wins)+'\n'
table+=r"""\bottomrule
\end{tabular*}
\end{table}
"""
out.mkdir(exist_ok=False,parents=True)
emit('trajectory_by_run.csv',lines);emit('trajectory_summary.csv',stats);emit('pairing.csv',paired)
emit('readout_by_seed.csv',results);emit('readout_summary.csv',sums);emit('readout_by_image.csv',items)
(out/'trace.tex').write_bytes(table.encode())
obj('summary.json',dict(scope='Post hoc validation contrasts, no new fitting, inference or threshold choice.',
  checks=dict(archived_runs=len(lines),paired_groups=len(paired),validation_checks=24*len(lines),
              frozen_models_readout=len(vtable),readout_image_scores=len(image),max_FP32_minus_BF16_abs_pp=max(err)),
  values=bands,details={
    'mean24':'Mean raw validation macro F1 over all 24 checkpoints within a schedule. Not running best, test F1, normalized AUC, wall time, or a prospective stopping rule.',
    'steps':'First scheduled check reaching the maximum validation F1 of the matched Base fit within the same budget and seed. Unreached runs are right-censored at the budget and sort after finite times for the median. Reported medians can fall between adjacent checks. Empty median indicates it cannot be estimated within the budget.',
    'readout':'For the same validation images and checkpoint, compute per-image F1 difference pixel minus product at cutoff 0.5. J=Joint training, P=Product training. Interaction I=delta_J minus delta_P. Both checkpoints selected on native validation F1 so their original readout is favored by selection. Distinct from the two-loss factorial interaction.',
    'stats':'Changes in points. SD uses n-1. Rows in trajectory_summary.csv summarize diff_mean24_vs_base_pp. LOO bounds are min and max leave-one-seed-out means. Repeated checks and images are not independent samples.'},
    pairing='All five arms share the common initialization digest and order digest per dataset, seed and budget. The order SHA-256 was recomputed from the saved order and dihedral arrays, the common hash was checked against the frozen record. No saved model loaded.'))
obj('checksums.json',dict(inputs=inputs,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
      outputs={p.name:sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}))
print(table)

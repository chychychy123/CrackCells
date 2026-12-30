"""Secondary analysis of fixed endpoints. No inference. NumPy and Python 3.11+."""
from pathlib import Path
from collections import defaultdict
from itertools import product, permutations
import hashlib, csv, sys, json
import numpy as np

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / 'recheck'
ds = {'DeepCrack': 237, 'CrackForest': 24, 'CrackTree260': 50}
seeds = (1240,1241,1242)
arms = ('B','J0','D0')
shifts = ((0,1),(0,-1),(1,0),(-1,0))
R, entropy = 10000, 20261220
manifest = json.loads((root/'cv_full.json').read_text())
hashes = {}
def require(ok, what):
    if not ok: raise ValueError(what)
def checked(file):
    p = root/file
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    require(digest == manifest[file],file)
    hashes[file] = digest
    return p
def saved(file):
    return json.loads(checked(file).read_text(encoding='utf-8'))
def csv_rows(name):
    with checked('merged_r1/'+name+'.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['arm'] in arms: yield r
def output(name, rows):
    with (here/name).open('w',newline='',encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
receipt = saved('merged_r1/end_receipt.json')
require(receipt['passed'],'end receipt')
ids = {t: saved('test/'+t+'.json')['ids'] for t in ds}
pairs = []
for d, n in ds.items():
    require(len(ids[d]) == len(set(ids[d])) == n, (d,n))
    for seed in seeds:
        states = set()
        for arm in arms:
            name = f'{d}_{arm}_{seed}'
            f = 'predictions/'+name+'/receipt.json'
            s = saved(f)['source']
            require(receipt['model_files'][name] == hashes[f] and
                    (s['ds'],s['arm'],s['seed'],s['steps']) == (d,arm,seed,720),name)
            states.add((s['common'],s['order']))
        require(len(states)==1, (d,seed,states))
        common,order=states.pop()
        pairs.append(dict(source=d,seed=seed,common=common,order=order))
def key(r): return (r['source'],r['target'],r['arm'],int(r['seed']))
observed=defaultdict(dict)
for r in csv_rows('end_per_image'):
    k=key(r)
    if k[0]==k[1]: continue
    i=r['image']
    y=float(r['F1'])
    tp,fp,fn=[float(r[f]) for f in ('TP','FP','FN')]
    require(0<=y<=1 and i not in observed['F1',*k] and
            abs(y-2*tp/(2*tp+fp+fn))<1e-10, (k,i,y))
    observed['F1',*k][i]=y
for r in csv_rows('end_directions'):
    k=key(r)
    i=(r['image'],(int(r['dy']),int(r['dx'])))
    for metric in ('flips','MAE'):
        y=float(r[metric])
        require(0<=y<=1 and i not in observed[metric,*k], (metric,k,i,y))
        if metric=='flips':
            require(abs(y*208**2-round(y*208**2))<1e-6,('lattice',k,i))
        observed[metric,*k][i]=y
existing = {}
for src,metrics in (('end_models',('F1',)),('end_sensitivity',('flips','MAE'))):
    for r in csv_rows(src):
        for metric in metrics:
            existing[metric,*key(r)]=float(r[metric])
directions=list(permutations(ds,2))
scopes={'F1':directions, 'flips':[(d,d) for d in ds], 'MAE':[(d,d) for d in ds]}
rng=np.random.default_rng(entropy)
def draws(n):
    w=np.zeros((R,n))
    np.add.at(w,(np.arange(R)[:,None],rng.integers(n,size=(R,n))),1)
    return w/n
seed_weights=draws(len(seeds))
image_weights={t:draws(n) for t,n in ds.items()}
results=[]; singles=[]
def summarize(metric,src,tgt,x,boots):
    # x indexed by seed then method. The shared bootstrap sample is kept across all cells.
    avg=x.mean(0)
    rec=dict(metric=metric,source=src,target=tgt,**dict(zip(arms,avg)))
    for j,i in ((2,1),(2,0),(1,0)):
        name=arms[j]+'-'+arms[i]
        lo,hi=np.quantile(boots[:,j]-boots[:,i],[0.025,0.975])
        rec[name]=avg[j]-avg[i]
        rec[name+'_lo']=lo
        rec[name+'_hi']=hi
    results.append(rec)
    for seed,row in zip(seeds,x):
        singles.append(dict(metric=metric,source=src,target=tgt,seed=seed,**dict(zip(arms,row)),
                            D0_J0=row[2]-row[1],D0_B=row[2]-row[0],J0_B=row[1]-row[0]))
    print(metric,src,tgt,' '.join(f'{a:.6f}' for a in list(rec.values())[3:]))
for m,cells in scopes.items():
    avgs=[]; bs=[]
    for s,t in cells:
        keys = ids[t] if m=='F1' else list(product(ids[t],shifts))
        X=np.empty((ds[t],len(seeds),len(arms)))
        for a,arm in enumerate(arms):
            for j,seed in enumerate(seeds):
                k=(m,s,t,arm,seed)
                block=observed.pop(k)
                require(set(block)==set(keys), ('unpaired',k))
                vals=np.array([block[i] for i in keys]).reshape(ds[t],-1).mean(1)
                require(abs(vals.mean()-existing[k])<1e-10,k)
                X[:,j,a]=100*vals
        samp=(image_weights[t]@X.reshape(ds[t],-1)).reshape(R,len(seeds),len(arms))
        b=np.einsum('rs,rsa->ra',seed_weights,samp)
        summarize(m,s,t,X.mean(0),b)
        avgs.append(X.mean(0)); bs.append(b)
    summarize(m,'equal','directions' if m=='F1' else 'domains',np.mean(avgs,0),np.mean(bs,0))
require(not observed,'extra records')
output('paired_means.csv',results)
output('paired_seeds.csv',singles)
(here/'checks.json').write_text(json.dumps(dict(images=ids,paired_common_and_order=pairs,
    sha256=hashes,numpy=np.__version__,draws=R,seed=entropy,steps=720,
    units='percent or percentage points',source_weights='equal across directions (F1) or domains (MAE, flips)'),
    indent=2)+'\n')


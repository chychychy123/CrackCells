"""DeepCrack filename-family sensitivity. CPU-only, post hoc, no pixel or model input.
Usage: python family.py --root revision_strength/CrackCells --out fresh_directory
Python 3.9+, NumPy. This never changes the training or primary test splits.
"""
from pathlib import Path
import argparse,csv,json,re
from hashlib import sha256
from collections import Counter
import numpy as np

a=argparse.ArgumentParser(description=__doc__)
a.add_argument('--root',type=Path,required=True)
a.add_argument('--out',type=Path,required=True)
opt=a.parse_args()
R=opt.root
out=opt.out
inputs={}
def source(k):
    path=R/k
    inputs[k]=sha256(path.read_bytes()).hexdigest()
    return path
def load(k):
    return json.loads(source(k).read_text(encoding='utf-8-sig'))
def emit(k,rows):
    with (out/k).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def obj(k,v):
    (out/k).write_bytes((json.dumps(v,allow_nan=False,indent=2,sort_keys=True)+'\n').encode())
def family(k):
    return re.sub(r'-[0-9]+$','',k)
records=load('DeepCrack.json')['files']
manifest=load('data/index.json')['DeepCrack']
assert manifest['inputs']['DeepCrack.json']==inputs['DeepCrack.json']
near=load('review/near_pair.json')
assert near['split']=='fit'
names={sp:{k['id']:k for k in records if k['selection_split']==sp} for sp in ['train','val','test']}
assert [len(v) for v in names.values()]==[240,60,237]
for sp,items in names.items():
    prefix='test_' if sp=='test' else 'train_'
    assert {prefix+s for s in items}=={manifest['ids'][i] for i in manifest[sp]}
assert near['train'] in names['train'] and near['test'] in names['test']
families={sp:set(map(family,items)) for sp,items in names.items()}
seen=families['train']|families['val']
overlap=seen&families['test']
basename_overlap=(set(names['train'])|set(names['val']))&set(names['test'])
for k in basename_overlap:
    assert names['test'][k]['rgb_pixel_sha256'] != (names['train'].get(k) or names['val'][k])['rgb_pixel_sha256']
all_test=sorted(names['test'])
tests={s:[] for s in all_test}
with source('final/images.csv').open(encoding='utf-8-sig',newline='') as f:
    table=csv.DictReader(f)
    for x in table:
        if x['net']!='R18' or x['stage']!='clean' or x['ds']!='DeepCrack' or x['arm'] not in ('U','In'): continue
        tp,fp,fn=map(int,(x['tp'],x['fp'],x['fn']))
        score=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.0
        assert abs(score-float(x['F1']))<1e-10 and x['id'].startswith('test_')
        tests[x['id'][5:]].append((int(x['seed']),x['arm'],score))
seeds=list(range(1234,1240))
metrics={};cases=[]
for s in all_test:
    q=tests[s]
    assert len(q)==12 and {(seed,arm) for seed,arm,f in q}=={(k,label) for k in seeds for label in ['U','In']}
    metrics[s]={a:np.array([100*f for seed,arm,f in sorted(q) if arm==a]) for a in ['U','In']}
    cases.append(dict(image='test_'+s,family=family(s),basename_overlap=int(s in basename_overlap),
                      family_overlap=int(family(s) in overlap),near_duplicate_flag=int(s==near['test']),
                      **{'delta_'+str(seed):z for seed,z in zip(seeds,metrics[s]['In']-metrics[s]['U'])}))
summary=[];seedwise=[]
for key in ('all','no_overlap','no_overlap_or_flag'):
    cohort=[s for s in all_test if key=='all' or (family(s) not in overlap and (key=='no_overlap' or s!=near['test']))]
    fam=sorted(set(map(family,cohort)))
    n=len(fam)
    vals={a:np.stack([metrics[s][a] for s in cohort]) for a in ('U','In')}
    delta=vals['In']-vals['U']
    for i,seed in enumerate(seeds):
        seedwise.append(dict(subset=key,n_images=len(cohort),n_families=n,seed=seed,
                             Base=vals['U'][:,i].mean(),Joint=vals['In'][:,i].mean(),difference_pp=delta[:,i].mean()))
    sums=np.zeros((n,6))
    counts=np.zeros(n)
    for i,s in enumerate(cohort):
        j=fam.index(family(s));sums[j]+=delta[i];counts[j]+=1
    assert counts.sum()==len(cohort) and counts.min()>0
    rng=np.random.default_rng(20261217)
    sd=rng.multinomial(6,np.ones(6)/6,10000)/6
    ff=rng.multinomial(n,np.ones(n)/n,10000)
    boot=(sd*(ff@sums)/(ff@counts)[:,None]).sum(1)
    l,h=np.percentile(boot,[2.5,97.5])
    summary.append(dict(subset=key,n_images=len(cohort),n_families=n,Base=vals['U'].mean(),
                        Joint=vals['In'].mean(),delta_pp=delta.mean(),low=l,high=h,seed_wins=int((delta.mean(0)>0).sum()),
                        equal_family_delta_pp=(sums/counts[:,None]).mean()))
notes={
 'purpose':'Sensitivity only. Use archived DeepCrack image F1 at 0.5 in 6 paired 720-update R18 runs. The primary sample stays fixed.',
 'rule':'Use exact case-sensitive file stems after removing directory, extension and any partition prefix. Remove one terminal hyphen followed by one or more decimal digits. No other text changes. Names only approximate possible repeated scenes, with both false merges and false splits.',
 'families':{k:len(v) for k,v in families.items()},
 'fit_test_families':sorted(families['train']&families['test']),
 'val_test_families':sorted(families['val']&families['test']),
 'overlap_n_by_test_family':dict(Counter(family(k) for k in all_test if family(k) in overlap)),
 'same_basename_but_different_rgb_sha':sorted(basename_overlap),
 'near_duplicate_flag':near,
 'subsets':'all includes all 237 test images. no_overlap drops test families found in either train or validation. no_overlap_or_flag also drops the previous thumbnail flag, test_11216.',
 'bootstrap':'Reinitialize NumPy default_rng(20261217) per subset. Independently draw six seeds and n filename families with replacement 10,000 times, where n is the subset family count. Pair methods across draws. Each sampled family contributes all member images. Use the image-weighted mean and its 2.5th and 97.5th percentiles. Equal-family difference is a separate sensitivity estimate only. Intervals describe these data without claiming independent physical sites.',
 'software':{'numpy':np.__version__}
}
out.mkdir(exist_ok=False,parents=True)
emit('family_images.csv',cases)
emit('family_by_seed.csv',seedwise)
emit('family_summary.csv',summary)
obj('family_rules.json',notes)
obj('family_checksums.json',dict(inputs=inputs,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                 outputs={p.name:sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}))
print((out/'family_summary.csv').read_text())

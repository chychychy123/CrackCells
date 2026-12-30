"""Local CPU-only audit of the additional validation-partition transfer results.

Run from this study tree using python new_domain/review/analyze_external.py.
Inputs are the saved CSVs, target/source manifests and frozen training receipts.
If available, target input/label hashes are checked against paved.npz. The raw
prediction files used upstream by stats.py are not needed or imported here.
"""
import csv,hashlib,json,re
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
RAW=OUT.parent
HOME=RAW.parent
BASE=HOME/'CrackCells'/'halfcell'
DS=('DeepCrack','CrackForest','CrackTree260')
ARMS=('B','J0','D0','J2','D2')
SEEDS=(1240,1241,1242)
METRICS=('F1','positiveF1','any_fp')
AUDIT=dict(inputs={},validation_partition='Rossini et al. Zenodo 20040434 val',
           steps=720,seeds=SEEDS,methods=ARMS,sources=DS,threshold='p > 0.5',
           units='F1 and alarm rates in percent. Rank contrasts in percentage points.',
           limitations='Source hashes and per-image counts checked. Rank arithmetic uses the supplied 16 contrasts. No rank or image inference rerun.')
def check(x,reason):
    if not x:raise ValueError(reason)
def sha(buf):return hashlib.sha256(buf).hexdigest()
def track(p):
    AUDIT['inputs'][p.relative_to(HOME).as_posix()]=sha(p.read_bytes())
    return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def digest(s):return re.fullmatch('[0-9a-f]{64}',s) is not None
def records(name):
    with track(RAW/name).open(encoding='utf-8-sig',newline='') as fp:
        for r in csv.DictReader(fp):
            check(None not in r and None not in r.values(),name)
            yield r
def output(name,items):
    with (OUT/name).open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def masks():
    seen=set()
    for ds in DS:
        for dr in (HOME/'recheck'/'test',BASE/'data'):
            seen.update(read(dr/(ds+'.json'))['x'])
    seen.update(t['x'] for t in read(HOME/'recheck'/'independent'/'road.json')['manifest'])
    seen.update(t['x'] for t in read(BASE/'data'/'Masonry.json')['records'])
    target=read(RAW/'paved.json')
    rows=target['manifest']
    check(len(rows)==len({t['id'] for t in rows})==498,'498 named pairs')
    check(len(rows)==len({t['x']for t in rows}),'duplicate target image')
    if (RAW/'paved.npz').is_file():
        p=track(RAW/'paved.npz')
        check(AUDIT['inputs']['new_domain/paved.npz']==target['sha'],'paved hash')
        with np.load(p,allow_pickle=False) as z:
            x,y=z['x'],z['y']
            check(z['ids'].tolist()==[r['id'] for r in rows],'target ID mismatch')
            check(y.shape==x.shape==(498,224,224) and y.dtype==bool,'mask shape')
            for i,t in enumerate(rows):
                check(t['x']==sha(x[i].tobytes()) and t['y']==sha(y[i].tobytes())
                      and t['count']==int(y[i].sum()),t['id'])
        AUDIT['paved_arrays_checked']=True
    else:AUDIT['paved_arrays_checked']=False
    keep=read(RAW/'retained.json')
    check(keep['ids']==[r['id'] for r in rows if r['x'] not in seen] and
          keep['excluded']==[r['id'] for r in rows if r['x'] in seen],'exclusions')
    totals={r['id']:r['count'] for r in rows if r['x'] not in seen}
    n=len(totals)
    npos=sum(v>0 for v in totals.values())
    AUDIT.update(prior_unique_resized_gray_hashes=len(seen),excluded=keep['excluded'],
                 retained=n,positive=npos,empty=n-npos,
                 positive_levels_but_empty_after_processing=[r['id']for r in rows
                     if r['count']==0 and max(r['levels'])>0 and r['x'] not in seen])
    return totals
def perf(totals):
    n=len(totals)
    hash_ref=read(BASE/'sha.json')
    def key(r):return r['dataset'],int(r['seed']),r['arm']
    groups={(ds,s,a):{} for ds in DS for s in SEEDS for a in ARMS}
    max_error=0.
    for r in records('per_image.csv'):
        group=groups[key(r)]
        im=r['image']
        h,f,m=[int(r[t]) for t in ('TP','FP','FN')]
        check(im not in group and min(h,f,m)>=0 and h+m==totals[im] and h+f+m<=224**2,r)
        score=2*h/(2*h+f+m) if 2*h+f+m>0 else 1.
        max_error=max(max_error,abs(score-float(r['F1'])))
        group[im]=(score,int(f>0),f)
    items=list(records('external.csv'))
    ext={key(r):r for r in items}
    check(len(items)==len(ext)==45 and ext.keys()==groups.keys(),'missing/duplicate runs')
    non=np.array([v>0 for v in totals.values()])
    table={}
    counts=[]
    for ds in DS:
        for s in SEEDS:
            checks=set()
            for a in ARMS:
                k=ds,s,a
                g=groups[k]; r=ext[k]
                run=f'{ds}_{a}_{s}'
                path=f'runs/{run}/complete.json'
                meta=read(BASE/path)
                check(AUDIT['inputs']['CrackCells/halfcell/'+path]==hash_ref[path],run)
                check((meta['steps'],meta['ds'],meta['arm'],meta['seed'],meta['files']['last.pt'])==
                      (720,ds,a,s,r['weight']) and digest(r['prob']),run)
                checks.add((meta['common'],meta['order']))
                check(list(g)==list(totals) and int(r['n'])==n and int(r['nonempty'])==non.sum(),run)
                score,alarm,fp=np.array(list(g.values())).T
                vals=np.array([score.mean(),score[non].mean(),alarm[~non].mean()])
                max_error=max(max_error,abs(vals-np.array([float(r[t]) for t in METRICS])).max(),
                             abs(vals[0]-(vals[1]*non.mean()+(1-vals[2])*(1-non.mean()))))
                table[k]=100*vals
                counts.append(dict(dataset=ds,seed=s,arm=a,**dict(zip(METRICS,table[k])),
                              empty_any_alarm=int(alarm[~non].sum()),empty_count=int((~non).sum()),
                              empty_false_pixels=int(fp[~non].sum())))
            check(len(checks)==1,('unpaired',ds,s))
    check(max_error<1e-10,'metric mismatch')
    AUDIT.update(external_rows=len(ext),image_rows=n*len(ext),paired_groups=9,
                 max_metric_error_raw=float(max_error))
    output('scores_by_seed.csv',counts)
    means=[]
    for ds in DS+('mean',):
        sources=DS if ds=='mean' else (ds,)
        for a in ARMS:
            vals=np.array([[table[d,s,a]for d in sources]for s in SEEDS]).mean(1)
            row=dict(source=ds,arm=a)
            for i,k in enumerate(METRICS):
                row[k]=vals[:,i].mean()
                row[k+'_min']=vals[:,i].min()
                row[k+'_max']=vals[:,i].max()
                for s,v in zip(SEEDS,vals[:,i]):row[f'{k}_{s}']=v
            means.append(row)
    output('external_summary.csv',means)
    return means
def rank_gaps():
    src=list(records('gaps.csv'))
    gap={(r['dataset'],int(r['seed']),int(r['origin'])):r for r in src}
    check(len(gap)==len(src)==18,'missing/duplicated rank rows')
    report=[]; trial=[]
    for ds in DS:
        rows=[]
        for s in SEEDS:
            d=dict(source=ds,seed=s)
            for a in (0,2):
                z=gap[ds,s,a]
                C=np.array([float(z[f'C{i}']) for i in range(16)])
                check(np.all(np.isfinite(C)) and np.abs(C).max()<=200,ds)
                idx=5*a
                delta=C[idx]-C[10-idx]
                margin=np.delete(C,idx).min()-C[idx]
                check(abs(delta-float(z['gap']))<1e-10 and int(z['strict'])==int(margin>0)
                      and C.argmin()==int(z['best']),z)
                d[f'G{a}']=delta
                d[f'margin{a}']=margin
                d[f'strict{a}']=int(margin>0)
            d['H']=(d['G0']+d['G2'])/2
            d['both_negative']=int(d['G0']<0 and d['G2']<0)
            rows.append(d);trial.append(d)
        rec=dict(source=ds)
        for m in ('G0','G2','H'):
            rec[m]=np.mean([r[m] for r in rows])
            for r in rows:rec[m+'_'+str(r['seed'])]=r[m]
        rec.update(both_means_negative=int(rec['G0']<0 and rec['G2']<0),
                   seeds_both_negative=sum(r['both_negative']for r in rows),
                   strict=sum(r['strict0']+r['strict2']for r in rows))
        report.append(rec)
    output('location_by_seed.csv',trial)
    output('location_summary.csv',report)
    passed=sum(r['both_means_negative'] for r in report)
    AUDIT.update(sources_with_both_negative=passed,pass_at_least_two=(passed>=2),
                 pairs_with_both_negative=sum(r['both_negative']for r in trial),
                 strict_recoveries=sum(r['strict']for r in report))
    return report
if __name__=='__main__':
    check(track(RAW/'exitcode').read_text().strip()=='0','server status')
    hashes=dict((f,d) for d,f in re.findall(r'^([0-9a-f]{64})  newdomain/(\S+)$',
                                        track(RAW/'log').read_text(),re.MULTILINE))
    for f in ('external.csv','per_image.csv','gaps.csv','paved.json','stats.py','domain.py','plan.md'):
        check(sha(track(RAW/f).read_bytes())==hashes[f],('remote hash',f))
    totals=masks()
    perfdata=perf(totals)
    gapdata=rank_gaps()
    (OUT/'external_checks.json').write_text(json.dumps(AUDIT,indent=2)+'\n',encoding='utf-8')
    for row in gapdata:print('Rank',row)
    for r in perfdata: print(r['source'],r['arm'],*(round(r[c],4)for c in METRICS))
    print({k:v for k,v in AUDIT.items() if k!='inputs'})


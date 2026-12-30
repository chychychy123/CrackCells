"""Independent CPU audit against archived CrackCells tables, no model loading.
Call: python audit17.py --metrics ../saved/metrics --archive ../../format_ICME27/CrackCells/final --out audit17.json
"""
import csv
import argparse
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def selected(v):
    return v['group'] in ('res','support','newseeds') and v['arm'] in ('U','In') and v['net']=='R18' and v.get('stage','clean')=='clean'

def key(v):
    return v['ds'],int(v['seed']),v['arm']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=HERE.parent.parent/"format_ICME27/CrackCells/final")
    p.add_argument("--metrics",type=Path,default=HERE.parent/"saved/metrics")
    p.add_argument("--out",type=Path,default=HERE/"audit17.json")
    args=p.parse_args()
    f,m=args.archive,args.metrics
    record=json.loads((m/'complete.json').read_text())
    for name,h in record['files'].items():
        assert sha(m/name)==h,name
    assert sha(HERE/'metrics17.py')==record['script_sha']
    old={(key(v),v['id']):v for v in rows(f/'images.csv') if selected(v)}
    original={(key(v),v['id']):v for v in rows(f/'spatial_counts.csv') if v['arm'] in ('U','In')}
    assert len(old)==len(original)==3732
    errors=defaultdict(float)
    seen=set()
    for v in rows(m/'images.csv'):
        index=(key(v),v['id'])
        assert index not in seen
        seen.add(index)
        older,fp=old[index],original[index]
        assert all(v[w]==older[w] for w in ('tp','fp','tn','fn'))
        assert int(v["inFP_05"])==int(fp['occupied_FP'])
        assert int(v["fp"])-int(v["inFP_05"])==int(fp['empty_FP'])
        for metric in ('F1','BF1'):
            errors[metric]=max(errors[metric],abs(float(v[metric])-float(older[metric])))
        assert v["hd_single_empty"]=="0"
        assert int(v['cc_abs'])==abs(int(v['pred_cc'])-int(v['gt_cc']))
        assert 0<=float(v['HD95'])<=math.hypot(223,223)
        assert all(0<=float(v[x])<=1 for x in ('clDice','skel_precision','skel_recall'))
    assert seen==set(old)==set(original)
    prior=defaultdict(list)
    for v in rows(f/'pr_counts.csv'):
        if selected(v):
            prior[key(v)].append(v)
    checked=0
    max_excess=defaultdict(float)
    for v in rows(m/'runs.csv'):
        with np.load(m/'curves'/(v['name']+'.npz')) as c:
            score=c['score'].astype(float)
            tp,fp,ins=map(lambda k:c[k].astype(np.int64),('tp','fp','fp_in'))
        assert len(prior[key(v)])==101
        assert np.all(np.diff(score)<0)
        assert (np.diff(tp)>=0).all() and (np.diff(ins)>=0).all() and (np.diff(fp-ins)>=0).all()
        for q in prior[key(v)]:
            # The archived grid used np.linspace and strict thresholding.
            h=np.linspace(0,1,101)[int(round(float(q['threshold'])*100))]
            levels=(score>h).sum()
            matching=(int(tp[levels-1]),int(fp[levels-1])) if levels else (0,0)
            assert matching==(int(q['tp']),int(q['fp'])), (v['name'],q,matching)
            assert int(tp[-1])==int(q['tp'])+int(q['fn'])
            checked+=1
        # Separate scalar accumulation and integer ratio tests on all score levels.
        ap_parts=[]
        last=0
        p_hits=[]
        r_hits=[]
        bt=int(v['target_tp'])
        bf=int(v['target_fp'])
        for i,(t,b) in enumerate(zip(tp.tolist(),fp.tolist())):
            if t>last:
                ap_parts.append((t-last)/int(tp[-1])*(t/(t+b)))
            last=t
            if t>=bt:
                r_hits.append(i)
            if t*(bt+bf)>=bt*(t+b):
                p_hits.append(i)
        errors['AP']=max(errors['AP'],abs(math.fsum(ap_parts)-float(v['AP'])))
        assert int(tp[r_hits[0]])==int(v['TP_at_R']) and int(fp[r_hits[0]])==int(v['FP_at_R'])
        assert int(ins[r_hits[0]])==int(v['inFP_at_R'])
        assert int(tp[p_hits[-1]])==int(v['TP_at_P']) and int(fp[p_hits[-1]])==int(v['FP_at_P'])
        excess=float(v['R_at_R'])-float(v['target_R'])
        assert excess>=0
        max_excess[v['ds']]=max(max_excess[v['ds']],excess*100)
    assert checked==3636 and max(errors.values())<1e-10
    audit=dict(hashes_match=len(record['files']), archived_thresholds=checked, archived_image_counts=len(seen),
               max_absolute_difference=errors, maximum_recall_overshoot_pp=max_excess,
               metrics_receipt_sha=sha(m/'complete.json'),
               archive_sha={name:sha(f/name) for name in ('images.csv','pr_counts.csv','spatial_counts.csv')},
               note='GT/prediction count comparisons at 0.5 and 101 archived thresholds. Exact ranked AP and matched-point arithmetic separately checked. Shape metrics except BF1 only range-checked.')
    report=json.dumps(audit, indent=2)
    print(report)
    args.out.write_text(report+"\n",encoding='utf-8')

if __name__=='__main__':
    main()

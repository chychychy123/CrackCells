"""CrackCells post-hoc grid-phase audit. NumPy only, no models, no optimization.
Run in unet_20261216 with the original review17/metrics/ and review17/distance/:
    python -B -u review17/phase17.py --root . --workers 2
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE=Path(__file__).resolve().parent
NTEST={"CrackForest":24, "CrackTree260":50, "DeepCrack":237}
SEEDS=tuple(range(1234,1240))
CODES={"U":0,"Aux":2,"Local":5,"In":4}
EARLY={"U":"res18","Aux":"support_audit","Local":"replicate","In":"support_audit"}
OFFSETS=[(r,c) for r in range(4) for c in range(4)]
PAIRS=[("In","Aux"),("Local","U"),("In","U"),("Aux","U")]
RULES={
    "scope":"Descriptive post hoc decomposition of matched-recall false positives in existing clean test predictions. No model inference or parameter change. Do not treat the offsets as independent tests.",
    "arms":"U=Base, Aux=presence alone, Local=localization alone, In=Joint. Four paired direct pixel outputs. A-minus-B subtracts B from A.",
    "target":"Per dataset and seed, pool Base TP for p>0.5. Use the highest observed threshold attaining that TP count in each model. Reuse frozen U and In thresholds, apply the identical order-statistic rule to Aux and Local. Include entire ties. Check both strict and inclusive counts. Each model uses one mask for all phases.",
    "groups":"For background only, d=min Chebyshev distance to any GT-positive pixel. Analyze d=1,2,3. Positive/occupied means at least one GT-positive pixel in the same evaluation cell. Empty is the complement. No label interpolation.",
    "phase":"Phase (r,c) has cell starts (r+4i,c+4j) for all integers i,j. Cells are clipped at every image edge, never wrapped. Phase (0,0) is the original grid. Only the evaluation partition changes.",
    "standardization":"Within each exact distance and phase use pooled FP divided by eligible background separately for occupied and empty cells. All phases, seeds and cell types share weights w_d=N_d/(N_1+N_2+N_3), where N_d counts all background at d in this dataset.",
    "contrast":"contrast_pp=100*sum_d w_d [(FPR_A_occ-FPR_B_occ)-(FPR_A_empty-FPR_B_empty)]. Negative means the change in FPR is more negative in occupied cells. fp_image differences are raw FP counts divided by the number of images, without distance standardization.",
    "reference":"grid_gap_pp is the original (0,0) contrast minus the arithmetic mean of the other 15 contrasts, computed within paired seed and dataset before aggregation. Negative means more negative on the training grid. No best offset is selected.",
    "scope_limits":"All phases reuse images, masks and models. Raw counts, fractional rates and percentage-point contrasts describe the archived test predictions. They are neither a causal decomposition nor a randomization test. SD is sample SD across six paired seeds."
}

def check(ok,why):
    if not ok:
        raise ValueError(why)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def write(p,x):
    p.write_text(json.dumps(x,allow_nan=False,indent=2)+"\n",encoding="utf-8")

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def table(p,rows):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def distances(y):
    # 0 denotes GT or distance >=4. All 3x3 dilations use zero exterior.
    d=np.zeros(y.shape,np.uint8)
    reached=y
    for i in (1,2,3):
        a=reached.copy()
        a[:,1:] |= reached[:,:-1]
        a[:,:-1] |= reached[:,1:]
        b=a.copy()
        b[:,:,1:] |= a[:,:,:-1]
        b[:,:,:-1] |= a[:,:,1:]
        d[b & ~reached]=i
        reached=b
    return d

def occupancy(y,r,c):
    # Zero padding adds no positives. Cropping restores only true image pixels.
    n,h,w=y.shape
    top,left=(-r)%4,(-c)%4
    z=np.pad(y,((0,0),(top,(-h-top)%4),(left,(-w-left)%4)),mode="constant")
    dims=(n,z.shape[1]//4,4,z.shape[2]//4,4)
    return z.reshape(dims).any((2,4)).repeat(4,1).repeat(4,2)[:,top:top+h,left:left+w]

def partition(y):
    d=distances(y)
    near=np.flatnonzero(d)
    di=d.ravel()[near]
    den=np.bincount(di,minlength=4)[1:]
    w=den/den.sum()
    strata=np.empty((16,len(near)),np.uint8)
    population=np.empty((16,3,2),np.int64)
    for j,(r,c) in enumerate(OFFSETS):
        on=occupancy(y,r,c)
        check(on.shape==y.shape and not np.any(on & ~y & (d==0)) and np.all(on[y]),"occupancy bounds")
        strata[j]=2*(di-1)+(~on.ravel()[near])
        population[j]=np.bincount(strata[j],minlength=6).reshape(3,2)
        check(np.array_equal(population[j].sum(axis=1),den) and np.all(population[j]>0),"phase denominator")
    return near,strata,population,w

def load_scores(root,ds,seed,arm,ids,y,baseline):
    name=f"{ds}_{arm}_{seed}"
    family=EARLY[arm] if seed<1237 else "newseeds"
    run=root/family/"runs"/name
    plan=read(root/family/"protocol.json")
    check(plan["variants"][arm]==[0,CODES[arm]] and plan["steps"]==720 and seed in plan["seeds"],name+" protocol")
    sel=read(run/"selection.json")
    frozen_file=root/family/"selection_frozen.json"
    check(sel==read(frozen_file)[name] and sel["steps"]==720,name+" frozen selection")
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

def threshold(p,y,bt,frozen):
    positive_scores=p[y]
    count=positive_scores.size
    check(0<bt<=count,"invalid TP target")
    if frozen is None:
        # The bt-th greatest positive score gives the last score to include.
        k=count-bt
        positive_scores.partition(k)
        s=float(positive_scores[k])
    else:
        s=float(frozen["score_at_R"])
    strict=int(np.count_nonzero(positive_scores>s))
    inclusive=int(np.count_nonzero(positive_scores>=s))
    check(float(np.float32(s))==s and strict<bt<=inclusive,"not the first recall-reaching tie group")
    return s,strict,inclusive

def one_dataset(args):
    root,ds,cuts,reference=args
    m=read(root/"data/index.json")[ds]
    path=root/"data"/(ds+".npz")
    ids=[m["ids"][i] for i in m["test"]]
    check(sha(path)==m["cache_sha"] and len(set(ids))==len(ids)==NTEST[ds],ds+" GT")
    with np.load(path,allow_pickle=False) as z:
        y=z["y"][m["test"]].astype(bool)
    n=len(ids)
    check(y.shape==(n,224,224) and y.any((1,2)).all(),ds+" test mask size")
    near,lab,pop,w=partition(y)
    positives=int(y.sum())
    operating=[]; raw=[]; paired=[]; gaps=[]; exact=[]
    for seed in SEEDS:
        sk=dict(ds=ds,seed=seed)
        base=cuts[f"{ds}_U_{seed}"]
        bt=int(base["target_tp"])
        check(m["cache_sha"]==base["gt_sha"] and bt/positives==float(base["target_R"]),ds+" target")
        hist={}
        for arm in CODES:
            meta,p=load_scores(root,ds,seed,arm,ids,y,base)
            frozen=cuts[meta["name"]] if arm in ("U","In") else None
            s,strict,tp=threshold(p,y,bt,frozen)
            a=p>=s
            fp=int(a.sum())-tp
            if arm=="U":
                check((meta["fixed_tp"],meta["fixed_fp"])==(bt,int(base["target_fp"])),ds+" base count")
            near_mask=a.ravel()[near]
            bins=np.stack([np.bincount(region[near_mask],minlength=6).reshape(3,2) for region in lab])
            check(np.all(bins<=pop) and np.all(bins.sum(axis=2)==bins[0].sum(axis=1)),meta["name"]+" phase invariance")
            if frozen is not None:
                check(all(frozen[k]==meta[k] for k in ("order","common","pred_sha","best_sha")),meta["name"]+" original score")
                check((tp,fp,int(bins[0,:,0].sum()))==tuple(int(frozen[k]) for k in ("TP_at_R","FP_at_R","inFP_at_R")),
                      meta["name"]+" frozen counts")
            operating.append(dict(**sk,arm=arm,**meta,gt_sha=m["cache_sha"],frozen=int(frozen is not None),
                                  score_at_R=s,tp=tp,fp=fp,fp_near=int(bins[0].sum()),fp_far=fp-int(bins[0].sum()),
                                  target_tp=bt,strict_tp=strict,tied_tp=tp-strict,excess_tp=tp-bt,positives=positives,
                                  target_R=bt/positives,R_at_R=tp/positives,overshoot_pp=100*(tp-bt)/positives,P_at_R=tp/(tp+fp)))
            hist[arm]=bins
            del p,a,near_mask
            for j,(r,c) in enumerate(OFFSETS):
                for h in range(3):
                    po,pe=map(int,pop[j,h])
                    fo,fe=map(int,bins[j,h])
                    raw.append(dict(**sk,arm=arm,r=r,c=c,d=h+1,weight=float(w[h]),bg_occ=po,bg_empty=pe,
                                    fp_occ=fo,fp_empty=fe,fp_occ_image=fo/n,fp_empty_image=fe/n,
                                    fpr_occ=fo/po,fpr_empty=fe/pe))
        for plus,minus in PAIRS:
            key=dict(**sk,comparison=plus+"-"+minus)
            df=hist[plus]-hist[minus]
            rates=100*df/pop
            std=(rates*w[None,:,None]).sum(axis=1)
            dd=std[:,0]-std[:,1]
            for j,(r,c) in enumerate(OFFSETS):
                for h in range(3):
                    q,v=map(float,rates[j,h])
                    exact.append(dict(**key,r=r,c=c,d=h+1,weight=float(w[h]),delta_occ_pp=q,delta_empty_pp=v,
                                      contrast_pp=q-v,delta_fp_occ_image=float(df[j,h,0]/n),delta_fp_empty_image=float(df[j,h,1]/n)))
                paired.append(dict(**key,r=r,c=c,w1=float(w[0]),w2=float(w[1]),w3=float(w[2]),
                                   delta_occ_pp=float(std[j,0]),delta_empty_pp=float(std[j,1]),contrast_pp=float(dd[j]),
                                   delta_fp_occ_image=float(df[j,:,0].sum()/n),delta_fp_empty_image=float(df[j,:,1].sum()/n)))
            if (plus,minus)==("In","U"):
                archived=reference[ds,seed]
                check(abs(float(archived["contrast_pp"])-dd[0])<1e-10,ds+" original In-U grid contrast")
                check(np.max(np.abs(w-[float(archived["w"+str(j)]) for j in range(1,4)]))<1e-12,ds+" weight mismatch")
            gaps.append(dict(**key,original_pp=float(dd[0]),other15_pp=float(dd[1:].mean()),
                             grid_gap_pp=float(dd[0]-dd[1:].mean()),
                             original_occ_pp=float(std[0,0]),other15_occ_pp=float(std[1:,0].mean()),
                             original_empty_pp=float(std[0,1]),other15_empty_pp=float(std[1:,1].mean())))
        print(ds,seed,"16 phases and four paired contrasts verified",flush=True)
    return operating,raw,paired,gaps,exact

def means(rows,ids,mets,test):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in ids),[]).append(row)
    result=[]
    for key,items in groups.items():
        check(tuple(row["seed"] for row in items)==SEEDS,"incomplete seed set")
        entry=dict(zip(ids,key))
        for f in mets:
            a=np.array([i[f] for i in items],float)
            entry[f]=float(a.mean())
            entry[f+"_sd"]=float(a.std(ddof=1))
        entry["negative"]=sum(i[test]<0 for i in items)
        entry["zero"]=sum(i[test]==0 for i in items)
        entry["positive"]=sum(i[test]>0 for i in items)
        result.append(entry)
    return result

def main():
    t=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--metrics",default=HERE/"metrics",type=Path)
    parser.add_argument("--distance",default=HERE/"distance",type=Path)
    parser.add_argument("--out",default=HERE/"phase",type=Path)
    parser.add_argument("--workers",default=2,type=int,choices=(1,2,3))
    a=parser.parse_args()
    rt,met,dist,out=[p.resolve() for p in (a.root,a.metrics,a.distance,a.out)]
    rec=read(met/"complete.json")
    drec=read(dist/"complete.json")
    check(rec["run_count"]==36 and sha(rt/"data/index.json")==rec["index_sha"],"original index")
    check(sha(met/"complete.json")==drec["metrics_receipt_sha"],"original distance family")
    check(sha(met/"runs.csv")==rec["files"]["runs.csv"] and
          sha(dist/"contrast_paired.csv")==drec["files"]["contrast_paired.csv"],"source SHA")
    cuts={r["name"]:r for r in rows(met/"runs.csv")}
    previous={(r["ds"],int(r["seed"])):r for r in rows(dist/"contrast_paired.csv") if r["distance"]=="standardized_near"}
    check(len(cuts)==36 and len(previous)==18,"archive completeness")
    out.mkdir(parents=True,exist_ok=True)
    check(not any(out.iterdir()),"Refusing to overwrite. Use --out with an empty directory.")
    write(out/"definitions.json",RULES)
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        jobs=list(executor.map(one_dataset,[(rt,ds,cuts,previous) for ds in NTEST]))
    pts,raw,pairs,gaps,exact=[[v for job in jobs for v in job[i]] for i in range(5)]
    check(tuple(map(len,(pts,raw,pairs,gaps,exact)))==(72,3456,1152,72,3456),"missing outputs")
    values=("delta_occ_pp","delta_empty_pp","contrast_pp","delta_fp_occ_image","delta_fp_empty_image")
    ps=means(pairs,("ds","comparison","r","c"),values,"contrast_pp")
    gs=means(gaps,("ds","comparison"),("original_pp","other15_pp","grid_gap_pp","original_occ_pp","other15_occ_pp","original_empty_pp","other15_empty_pp"),"grid_gap_pp")
    es=means(exact,("ds","comparison","r","c","d"),values,"contrast_pp")
    for stem,rr in (("operating_points",pts),("strata",raw),("phase_paired",pairs),("phase_summary",ps),
                    ("grid_gap_paired",gaps),("grid_gap_summary",gs),("exact_paired",exact),("exact_summary",es)):
        table(out/(stem+".csv"),rr)
    write(out/"summary.json",dict(grid_gap=gs,phase=ps))
    write(out/"complete.json",dict(python=platform.python_version(),numpy=np.__version__,script_sha=sha(Path(__file__).resolve()),
          metrics_receipt_sha=sha(met/"complete.json"),distance_receipt_sha=sha(dist/"complete.json"),
          matched_arms=len(pts),original_thresholds_reused=sum(p["frozen"] for p in pts),
          original_grid_In_U_checks=18,maximum_recall_overshoot_pp=max(p["overshoot_pp"] for p in pts),
          workers=a.workers,seconds=time.monotonic()-t,files={p.name:sha(p) for p in sorted(out.iterdir())}))
    print("Complete",len(pts),"model points",len(pairs),"phase contrasts",round(time.monotonic()-t,2),"s",flush=True)

if __name__=="__main__":
    main()

"""Frozen-recall distance analysis for CrackCells. Post hoc CPU-only, no inference.
Requires numpy plus metrics17.py in the same directory and its archived metrics/.
Run under the root containing data/, res18/, support_audit/, and newseeds/:
  python -B -u review17/distance17.py --root .
"""
import argparse
import csv
import platform
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import metrics17 as m
import numpy as np

HERE = Path(__file__).resolve().parent
# Labels 1,3,5 encode d=1,2,3 occupied; 2,4,6 encode d=1,2,3 empty.
# 7 encodes d>=4, which cannot be inside a GT-occupied 4x4 cell.
STRATA = {
    ("d1","all"):(1,2), ("d2_3","all"):(3,4,5,6), ("d4plus","all"):(7,),
    ("near","all"):(1,2,3,4,5,6), ("all","all"):(1,2,3,4,5,6,7),
    ("d2","all"):(3,4), ("d3","all"):(5,6),
    ("d1","occupied"):(1,), ("d1","empty"):(2,),
    ("d2","occupied"):(3,), ("d2","empty"):(4,),
    ("d3","occupied"):(5,), ("d3","empty"):(6,),
    ("near","occupied"):(1,3,5), ("near","empty"):(2,4,6),
}
RULES = {
    "purpose":"Post hoc spatial decomposition of false positives at frozen Base recall targets. No re-estimation of thresholds. No causal interpretation.",
    "cut":"Both arms use p >= exact score_at_R archived in metrics/runs.csv. This includes entire ties. The target is pooled Base recall at p>0.5, same dataset and seed.",
    "distance":"Minimum Chebyshev distance to any GT-positive pixel on the 224x224 evaluation mask. Background d=1, d=2-3 and d>=4 partition all negative pixels. near is d=1-3.",
    "cell":"all ignores grid occupancy. occupied and empty split background by whether the top-left anchored nonoverlapping 4x4 GT cell contains any positive pixel. d>=4 occupied is geometrically impossible.",
    "unit":"FP counts per image average over every test image, including zero-count images. Pooled FPR = sum(FP)/sum(background pixels in the stratum). Ratios use [0,1]. Columns ending pp are percentage points. Delta = Joint minus Base, negative means fewer errors.",
    "within_distance":"At d=1,2,3 separately the contrast is delta FPR in occupied cells minus delta FPR in empty cells. Negative means a larger absolute FPR reduction in occupied cells.",
    "standardized":"The standardized_near row averages the three within-distance FPRs with common weights equal to all near background shares for this dataset, without using predictions. These are standardized rates, not pooled rates within a cell type.",
    "uncertainty":"Means and sample SD over the six paired seeds. Denominators are for one copy of the test set. Seed replication does not create independent test images. A missing per-image FPR denotes zero eligible background in that stratum."
}

def readrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def dilate(x):
    # One Chebyshev step, separable 3x3 max with exterior zero. Do not mix images.
    h = x.copy()
    h[:,1:] |= x[:,:-1]
    h[:,:-1] |= x[:,1:]
    v = h.copy()
    v[:,:,1:] |= h[:,:,:-1]
    v[:,:,:-1] |= h[:,:,1:]
    return v

def label_background(y):
    n,h,w = y.shape
    ok = y.reshape(n,h//4,4,w//4,4).any((2,4)).repeat(4,1).repeat(4,2)
    cat = np.where(y,0,7).astype(np.uint8)
    reached = y
    for d in range(1,4):
        grown = dilate(reached)
        shell = grown & ~reached
        cat[shell & ok] = 2*d-1
        cat[shell & ~ok] = 2*d
        reached = grown
    m.check(not (ok & ~reached).any(), "4x4 occupancy violated Chebyshev bound")
    m.check(np.array_equal(cat==0,y), "GT partition error")
    return cat

def hist(cat, mask=None):
    if mask is None:
        return np.stack([np.bincount(a.ravel(),minlength=8) for a in cat])
    return np.stack([np.bincount(a[b],minlength=8) for a,b in zip(cat,mask)])

def run_dataset(payload):
    root, ds, cuts, original = payload
    raw = root/"data"/(ds+".npz")
    index = m.read(root/"data/index.json")[ds]
    ids = [index["ids"][i] for i in index["test"]]
    n = len(ids)
    m.check(n==len(set(ids))==m.NTEST[ds] and m.sha(raw)==index["cache_sha"], ds+" GT mismatch")
    with np.load(raw,allow_pickle=False) as v:
        y = v["y"][index["test"]].astype(bool)
    m.check(y.shape==(n,224,224) and y.any((1,2)).all(), ds+" nonempty GT required")
    cat = label_background(y)
    pop = hist(cat)
    m.check(np.all(pop.sum(axis=1)==224*224),ds+" denominator")
    totals = pop.sum(axis=0)
    weights = totals[1:7].reshape(3,2).sum(axis=1)/totals[1:7].sum()
    m.check((totals[1:]>0).all() and abs(weights.sum()-1)<1e-12,ds+" invalid standardization")
    images, runs, contrasts, source = [], [], [], []
    for seed in m.SEEDS:
        key = dict(ds=ds,seed=seed)
        discovered = {}
        for arm in ("U","In"):
            info,p,a,counts = m.load_model_result(root,ds,seed,arm,ids,y)
            cut = cuts[info["name"]]
            m.check(all(info[k]==cut[k] for k in ("name","order","common","best_sha","pred_sha")),
                    info["name"]+" not the frozen source")
            m.check(cut["gt_sha"]==index["cache_sha"],ds+" frozen GT")
            score = float(cut["score_at_R"])
            m.check(np.isfinite(score) and np.float32(score)==score, "threshold must be an observed float32")
            predictions = p>=score
            bins = hist(cat, predictions)
            m.check(np.all(bins<=pop),ds+" counts exceed GT mask sizes")
            pairs = [original[(info["name"],i)] for i in ids]
            tp = bins[:,0]
            fp = bins[:,1:].sum(axis=1)
            fp_in = bins[:,[1,3,5]].sum(axis=1)
            m.check(np.array_equal(np.column_stack((tp,fp,fp_in)),np.array(pairs)),info["name"]+" archived image discrepancy")
            m.check((int(tp.sum()),int(fp.sum()),int(fp_in.sum())) ==
                    tuple(int(cut[k]) for k in ("TP_at_R","FP_at_R","inFP_at_R")),info["name"]+" archived run discrepancy")
            source.append(dict(**key,arm=arm,name=info["name"],pred_sha=info["pred_sha"],
                               gt_sha=cut["gt_sha"],score_at_R=score,target_R=float(cut["target_R"]),
                               actual_R=float(cut["R_at_R"]),excessTP_at_R=int(cut["excessTP_at_R"]),
                               tp=int(tp.sum()),fp=int(fp.sum()),inFP=int(fp_in.sum())))
            discovered[arm] = bins
            del p,a,predictions
        m.check(source[-1]["target_R"]==source[-2]["target_R"],ds+" paired recall mismatch")
        seedrows = {}
        for (distance,cell), bins in STRATA.items():
            group = dict(**key,distance=distance,cell=cell)
            d = pop[:,bins].sum(axis=1)
            u,j = [discovered[arm][:,bins].sum(axis=1) for arm in ("U","In")]
            for i,mid in enumerate(ids):
                den,b,z = int(d[i]),int(u[i]),int(j[i])
                images.append(dict(**group,id=mid,bg=den,base_fp=b,joint_fp=z,delta_fp=z-b,
                                   base_fpr=b/den if den else None,joint_fpr=z/den if den else None,
                                   delta_fpr_pp=100*(z-b)/den if den else None))
            den, b, z = int(d.sum()), int(u.sum()), int(j.sum())
            row = dict(**group,n=n,bg=den,base_fp=b,joint_fp=z,delta_fp=z-b,
                       base_fp_image=b/n,joint_fp_image=z/n,delta_fp_image=(z-b)/n,
                       base_fpr=b/den,joint_fpr=z/den,delta_fpr_pp=100*(z-b)/den)
            runs.append(row)
            seedrows[distance,cell] = row
        for field in ("bg","base_fp","joint_fp"):
            m.check(sum(seedrows[d,"all"][field] for d in ("d1","d2_3","d4plus"))==seedrows["all","all"][field],field)
            m.check(sum(seedrows["near",t][field] for t in ("occupied","empty"))==seedrows["near","all"][field],field)
        for k,dist in enumerate(("d1","d2","d3","standardized_near")):
            w = weights if k==3 else np.eye(3)[k]
            def rate(typ,arm):
                return float(sum(q*seedrows[d,typ][arm+"_fpr"] for q,d in zip(w,("d1","d2","d3"))))
            bo,jo,be,je = [rate(typ,arm) for typ in ("occupied","empty") for arm in ("base","joint")]
            contrasts.append(dict(**key,distance=dist,w1=float(w[0]),w2=float(w[1]),w3=float(w[2]),
                                  base_occ_fpr=bo,joint_occ_fpr=jo,base_empty_fpr=be,joint_empty_fpr=je,
                                  delta_occ_pp=100*(jo-bo),delta_empty_pp=100*(je-be),
                                  contrast_pp=100*((jo-bo)-(je-be))))
        print(ds,seed,"count checks and distance tables ready",flush=True)
    return images,runs,contrasts,source

def grouped(rows,keys,constants,fields,contrast):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    out = []
    for batch in groups.values():
        m.check(tuple(r["seed"] for r in batch)==m.SEEDS,"seed discrepancy")
        head = {k:batch[0][k] for k in keys+constants}
        m.check(all(all(r[k]==v for k,v in head.items()) for r in batch),"denominator mismatch")
        for field in fields:
            a = np.array([r[field] for r in batch],float)
            head[field] = float(a.mean())
            head[field+"_sd"] = float(a.std(ddof=1))
        changes = [r[contrast] for r in batch]
        head.update(decreased=sum(d<0 for d in changes),equal=sum(d==0 for d in changes),
                    increased=sum(d>0 for d in changes))
        out.append(head)
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--metrics",type=Path,default=HERE/"metrics")
    parser.add_argument("--out",type=Path,default=HERE/"distance")
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    args=parser.parse_args()
    root,met,out = [p.resolve() for p in (args.root,args.metrics,args.out)]
    t=time.monotonic()
    receipt = m.read(met/"complete.json")
    m.check(receipt["run_count"]==36 and receipt["image_rows"]==3732, "missing metrics runs")
    m.check(m.sha(Path(m.__file__))==receipt["script_sha"],"original metrics17.py mismatch")
    m.check(m.sha(root/"data/index.json")==receipt["index_sha"],"data index changed")
    for name in ("runs.csv","images.csv"):
        m.check(m.sha(met/name)==receipt['files'][name],name+" source mismatch")
    cuts = {v["name"]:v for v in readrows(met/"runs.csv")}
    original = {(r["ds"]+"_"+r["arm"]+"_"+r["seed"],r["id"]):
                tuple(int(r[k]) for k in ("tp_at_R","fp_at_R","inFP_at_R")) for r in readrows(met/"images.csv")}
    m.check(len(original)==3732 and len(cuts)==36,"duplicated archived records")
    out.mkdir(parents=True,exist_ok=True)
    m.check(not any(out.iterdir()),"Refusing to overwrite. Use a new --out directory.")
    m.write(out/"definitions.json",RULES)
    jobs = [(root,ds,cuts,original) for ds in m.NTEST]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts=list(pool.map(run_dataset,jobs))
    images,runs,contrasts,source = [[v for part in parts for v in part[i]] for i in range(4)]
    m.check((len(images),len(runs),len(contrasts),len(source))==(311*6*15,270,72,36),"incomplete output")
    summary=grouped(runs,("ds","distance","cell"),("n","bg"),
                    ("base_fp_image","joint_fp_image","delta_fp_image","base_fpr","joint_fpr","delta_fpr_pp"),
                    "delta_fp")
    xsummary=grouped(contrasts,("ds","distance"),("w1","w2","w3"),
                     ("base_occ_fpr","joint_occ_fpr","base_empty_fpr","joint_empty_fpr",
                      "delta_occ_pp","delta_empty_pp","contrast_pp"),"contrast_pp")
    for name,rows in (("images",images),("paired",runs),("summary",summary),("contrast_paired",contrasts),
                      ("contrast_summary",xsummary),("frozen_points",source)):
        m.table(out/(name+".csv"),rows)
    m.write(out/"summary.json",dict(strata=summary,contrast=xsummary))
    m.write(out/"complete.json",dict(python=platform.python_version(),numpy=np.__version__,
              script_sha=m.sha(Path(__file__).resolve()),metrics_receipt_sha=m.sha(met/"complete.json"),
              metrics17_sha=receipt["script_sha"],workers=args.workers,paired_image_strata=len(images),
              paired_run_strata=len(runs),contrasts=len(contrasts),frozen_points=len(source),
              seconds=time.monotonic()-t,files={p.name:m.sha(p) for p in sorted(out.iterdir())}))
    print("Complete",len(source),"frozen points",len(images),"paired image-strata",round(time.monotonic()-t,2),"s",flush=True)

if __name__=="__main__":
    main()

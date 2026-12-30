"""Post hoc DeepCrack sensitivity to repeated filenames and one near duplicate.

Runs entirely from stored sufficient statistics and manifests. Uses unmodified
720-update weights' outputs (seeds 1240, 1241, 1242). No fitting or inference.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
import csv, hashlib, json, re
from collections import Counter
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MERGED = ROOT/"recheck"/"merged_r1"
ARCHIVE = ROOT/"CrackCells"
FAMILY = ARCHIVE/"checks"/"schedule"/"family_results"
CROSS = ROOT/"icme_cross"
SEEDS = (1240,1241,1242)
ARMS = ("J0","D0","J2","D2")
SHIFTS = ((1,0),(-1,0),(0,1),(0,-1))
DRAWS, RNG = 10000, 20261220
DS = "DeepCrack"
sources = {}

def check(ok,what):
    if not ok:
        raise ValueError(what)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source(path,expected=None):
    value = digest(path)
    if expected is not None:
        check(value==expected,("bad source hash",path))
    sources[path.relative_to(ROOT).as_posix()] = value
    return path

def load(path,expected=None):
    return json.loads(source(path,expected).read_text(encoding="utf-8-sig"))

def rows(path,expected=None):
    with source(path,expected).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def save(name,out):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(out)

def family(name):
    return re.sub(r"-[0-9]+$","",name)

def roster():
    """Reconstruct exclusion flags from original files, check archived roster."""
    h=load(FAMILY/"family_checksums.json")
    sourcehash=h["inputs"]["DeepCrack.json"]
    raw=load(ARCHIVE/"DeepCrack.json",sourcehash)["files"]
    index=load(ARCHIVE/"data"/"index.json",h["inputs"]["data/index.json"])[DS]
    test=load(ROOT/"recheck"/"test"/"DeepCrack.json")
    check(test["manifest_sha"]==sourcehash==index["inputs"]["DeepCrack.json"],"unaligned split sources")
    names={k:{r["id"] for r in raw if r["selection_split"]==k} for k in ("train","val","test")}
    check(list(map(len,names.values()))==[240,60,237],"missing IDs")
    for k,items in names.items():
        prefix="test_" if k=="test" else "train_"
        check({index["ids"][i] for i in index[k]}=={prefix+s for s in items},k)
    ids=test["ids"]
    check({f"test_{s}" for s in names["test"]}==set(ids) and len(ids)==237,"inconsistent test IDs")
    overlap_train = set(map(family,names["train"])) & set(map(family,names["test"]))
    overlap_val = set(map(family,names["val"])) & set(map(family,names["test"]))
    check(not overlap_val and overlap_train=={"11142","11289","IMG_6536"},"unexpected family overlap")
    near=load(ARCHIVE/"review"/"near_pair.json",h["inputs"]["review/near_pair.json"])
    check(near["train"]=="11158" and near["test"]=="11216" and near["train"] in names["train"],"near pair")
    old={r["image"]:r for r in rows(FAMILY/"family_images.csv",h["outputs"]["family_images.csv"])}
    check(set(ids)==set(old),"disagreement with former sensitivity roster")
    roster=[]
    for key in ids:
        stem=key[5:]
        fam=family(stem)
        r=dict(image=key,family=fam,family_overlap=int(fam in overlap_train|overlap_val),
               near_duplicate_flag=int(stem==near["test"]))
        check(all(str(v)==old[key][k] for k,v in r.items()),r)
        r["retained"]=int(not (r["family_overlap"] or r["near_duplicate_flag"]))
        roster.append(r)
    check(sum(r["retained"] for r in roster)==217,"unexpected filtered cohort")
    return ids,roster

def arrays(ids):
    ix={s:i for i,s in enumerate(ids)}
    n=len(ids)
    # axis order: image, count origin, model, seed, direction, bin, statistic
    cells=np.full((n,2,4,3,4,6,4),np.nan)
    f1=np.full((n,2,3),np.nan)
    flip=np.full((n,2,3,4),np.nan)
    checklog=load(CROSS/"analysis_check.json")
    for r in rows(CROSS/"sums.csv",checklog["input_sha256"]["sums.csv"]):
        if r["dataset"]!=DS:
            continue
        i=ix[r["image"]]
        d=int(r["d"])-1
        check(d in (0,1,2),r)
        b=2*d+("enter","exit").index(r["transition"])
        q=cells[i,(0,2).index(int(r["u"])),ARMS.index(r["arm"]),SEEDS.index(int(r["seed"])),
                SHIFTS.index((int(r["dy"]),int(r["dx"]))),b]
        check(np.isnan(q[0]),("duplicate",r))
        q[:]=int(r["n"]),float(r["sum_dp"]),float(r["sum_flip"]),float(r["sum_abs"])
    for file in ("end_per_image.csv","end_directions.csv"):
        for r in rows(MERGED/file):
            if r["source"]!=DS or r["target"]!=DS or r["arm"] not in ARMS[:2]:
                continue
            k=ix[r["image"]],ARMS.index(r["arm"]),SEEDS.index(int(r["seed"]))
            if file=="end_per_image.csv":
                tp,fp,fn=(float(r[h]) for h in ("TP","FP","FN"))
                check(tp+fn>0 and np.isnan(f1[k]),r)
                f1[k]=2*tp/(2*tp+fp+fn)
                check(abs(f1[k]-float(r["F1"]))<1e-12,r)
            else:
                k+=SHIFTS.index((int(r["dy"]),int(r["dx"]))),
                check(np.isnan(flip[k]),r)
                flip[k]=float(r["flips"])
                count=flip[k]*208**2
                check(0<=count<=208**2 and abs(round(count)-count)<1e-9,r)
    for x in (cells,f1,flip):
        check(np.isfinite(x).all(),"missing/nonfinite values")
    counts=cells[...,0]
    check(np.array_equal(counts,np.broadcast_to(counts[:,:,:1,:1],counts.shape)),"unpaired site counts")
    check((counts>=0).all() and (counts.sum(axis=-1)<=208**2).all(),"invalid event counts")
    # Retain all directions within every image. Absolute changes are averaged
    # over six bins for Q, while S reverses the signs of the three entry bins.
    return (cells.sum(axis=4), f1*100, flip.mean(axis=-1)*100)

def run_one(subset,roster,arrays):
    selected=[i for i,r in enumerate(roster) if subset=="all" or
              (not r["family_overlap"] and (subset=="no_overlap" or not r["near_duplicate_flag"]))]
    ids=[roster[i]["family"] for i in selected]
    keys=sorted(set(ids))
    n,m=len(ids),len(keys)
    check((n,m)==dict(all=(237,60),no_overlap=(218,57),filtered=(217,56))[subset],(subset,n,m))
    # First row = observed sample. Each subsequent row is a shared bootstrap
    # family multiplicity vector expanded to all available images per family.
    rng=np.random.default_rng(RNG)
    sampled=rng.integers(m,size=(DRAWS,m))
    seed_ids=rng.integers(3,size=(DRAWS,3))
    mult=np.zeros((DRAWS+1,m))
    mult[0]=1
    np.add.at(mult[1:],(np.arange(DRAWS)[:,None],sampled),1)
    w=mult[:,[keys.index(j) for j in ids]]
    check((mult.sum(axis=1)==m).all(),"cluster draw size")
    n_draws=w.sum(axis=1)
    switch,f1,flip=(v[selected] for v in arrays)
    den=w@switch[:,:,0,0,:,0].reshape(n,12)
    check(den.min()>0,(subset,"empty resampled bins"))
    den=den.reshape(DRAWS+1,2,6)
    signed=np.array([-1.,1.,-1.,1.,-1.,1.])
    effects={}
    for key,col in [("prob",1),("binary",2)]:
        W=[]
        for u in (0,1):
            # Difference before pooling is exact because event counts match.
            diff=switch[:,u,::2,:,:,col]-switch[:,u,1::2,:,:,col]
            av=(w@diff.reshape(n,-1)).reshape(DRAWS+1,2,3,6)/den[:,u,None,None,:]
            W.append((av*signed).mean(-1)*100)
        effects[key+"_T0"]=W[0][:,0]-W[1][:,0]
        effects[key+"_Tb"]=W[1][:,1]-W[0][:,1]
        effects[key+"_T"]=(effects[key+"_T0"]+effects[key+"_Tb"])/2
    for a,arm in enumerate(ARMS[:2]):
        q=(w@switch[:,0,a,:,:,3].reshape(n,-1)).reshape(DRAWS+1,3,6)/den[:,0,None,:]
        effects["Q_"+arm]=q.mean(-1)*100
        effects["F1_"+arm]=(w@f1[:,a])/n_draws[:,None]
        effects["flip_"+arm]=(w@flip[:,a])/n_draws[:,None]
    for key in ("Q","F1","flip"):
        effects[key+"_D0-J0"]=effects[key+"_D0"]-effects[key+"_J0"]
    table=[]
    for name,x in effects.items():
        per_seed=x[0]
        draws=x[1:][np.arange(DRAWS)[:,None],seed_ids].mean(1)
        lo,hi=np.percentile(draws,[2.5,97.5])
        table.append(dict(subset=subset,images=n,families=m,outcome=name,
                          mean=per_seed.mean(),lo=lo,hi=hi,
                          n_positive=int((per_seed>0).sum()),n_negative=int((per_seed<0).sum()),
                          **{f"seed_{s}":per_seed[i] for i,s in enumerate(SEEDS)}))
    diag=dict(subset=subset,images=n,families=m,largest_family=max(Counter(ids).values()),
              singleton_families=sum(v==1 for v in Counter(ids).values()),
              min_draw_images=int(n_draws[1:].min()),max_draw_images=int(n_draws[1:].max()),
              min_draw_bin_pixels=int(den[1:].min()),grid_0_switches=int(den[0,0].sum()),
              grid_b_switches=int(den[0,1].sum()))
    return table,diag

def main():
    ids,r=roster()
    x=arrays(ids)
    table=[]
    checks=[]
    for subset in ("all","no_overlap","filtered"):
        result,diag=run_one(subset,r,x)
        table.extend(result)
        checks.append(diag)
    # Check every requested full-cohort point estimate against earlier statistics.
    ref={row["metric"]+"_"+row["contrast"]:float(row["mean"]) for row in rows(CROSS/"intervals.csv")
         if row["dataset"]==DS and row["contrast"] in ("T0","Tb","T")}
    ref.update({"Q_"+row["comparison"]:float(row["mean"]) for row in rows(MERGED/"orbit_sym.csv")
                if row["dataset"]==DS and row["metric"]=="Q" and row["comparison"] in ("J0","D0","D0-J0")})
    for row in rows(MERGED/"end_intervals.csv"):
        if row["dataset"]==DS and row["metric"] in ("F1","flips") and row["contrast"]=="D0-J0":
            ref[("F1" if row["metric"]=="F1" else "flip")+"_D0-J0"]=float(row["mean"])
    err={row["outcome"]:abs(row["mean"]-ref[row["outcome"]]) for row in table
         if row["subset"]=="all" and row["outcome"] in ref}
    check(len(err)==11 and max(err.values())<1e-10,err)
    save("family_intervals.csv",table)
    save("family_roster.csv",r)
    save("family_counts.csv",checks)
    metadata=dict(dataset=DS,units="percentage points",seeds=SEEDS,steps=720,bootstrap_seed=RNG,
                  bootstrap_draws=DRAWS,
                  resampling="Reset default_rng per cohort. Resample families then seeds independently with replacement, crossing each draw. Include all family members, keeping 4 directions together. Recompute denominators. Use image-weighted F1 and flip rate, equal distance/event bins for T and Q.",
                  counts=checks,excluded=Counter(row["family"] for row in r if not row["retained"]),
                  all_data_abs_checks=err,inputs=sources,script_sha256=digest(Path(__file__)),
                  outputs={k:digest(OUT/k) for k in ("family_intervals.csv","family_roster.csv","family_counts.csv")})
    (OUT/"family_checks.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(checks)
    for row in table:
        if row["subset"]=="filtered":
            print("{outcome:15} {mean:+.6f} [{lo:+.6f},{hi:+.6f}] n+={n_positive} n-={n_negative}".format(**row))

if __name__=="__main__":
    main()

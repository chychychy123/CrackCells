"""Paired 2x2 training-origin x counting-origin translation contrasts, step 720.

Run python icme_cross/analyze.py after sums.csv has been copied into this directory.
No model or pixel data are used. All reported results are percentage points.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "recheck" / "merged_r1"
DATASETS = {"DeepCrack":237, "CrackForest":24, "CrackTree260":50}
ARMS = ("J0","D0","J2","D2")
SEEDS = (1240,1241,1242)
GRID = (0,2)
METRICS = ("prob","binary")
DIRS = ((1,0),(-1,0),(0,1),(0,-1))
EVENTS = ("enter","exit")
DRAWS = 10_000
RANDOM_SEED = 20261220
TOL = 1e-10
SUMCOLS = "dataset arm seed image dy dx d transition n sum_dp sum_flip sum_abs u".split()

def read(path, fields=None):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        rd = csv.DictReader(f)
        if fields is not None and rd.fieldnames!=fields:
            raise ValueError(f"{path} expected columns {fields}, got {rd.fieldnames}")
        for r in rd:
            if None in r or None in r.values():
                raise ValueError(f"{path}, line {rd.line_num}: malformed record")
            yield r

def save(name, rows):
    dest = ROOT / name
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    temp.replace(dest)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(ok, detail):
    if not ok:
        raise ValueError(detail)

def reference():
    """Keep the upstream image order so the shared bootstrap is exactly replayable."""
    ids = {ds:{} for ds in DATASETS}
    for row in read(REF/"switch_sums.csv"):
        if row["arm"]=="J0" and int(row["seed"])==SEEDS[0]:
            roster = ids[row["dataset"]]
            roster.setdefault(row["image"],len(roster))
    for ds in DATASETS:
        check(len(ids[ds])==DATASETS[ds], (ds,len(ids[ds])))
    scores = {(r["dataset"],r["arm"],int(r["seed"]),r["metric"]):r
              for r in read(REF/"switch_per_seed.csv")
              if r["arm"] in ARMS[:2] and r["metric"] in METRICS}
    intervals = {(r["dataset"],r["comparison"],r["metric"]):r
                 for r in read(REF/"switch_intervals.csv")
                 if r["comparison"] in ("J0","D0","J0-D0") and r["metric"] in METRICS}
    check((len(scores),len(intervals))==(36,18), "Invalid number of reference rows")
    return ids, scores, intervals

def collect(records, ids):
    # order: counting grid, arm, seed, image, direction, six distance/event bins,
    # sufficient statistics (number of pixels, signed probability and hard flips).
    cubes = {ds:np.full((2,4,3,n,4,6,3),np.nan) for ds,n in DATASETS.items()}
    rows = 0
    for r in records:
        ds = r["dataset"]
        a = cubes[ds]
        d = int(r["d"])
        check(d in (1,2,3), r)
        key = (GRID.index(int(r["u"])), ARMS.index(r["arm"]), SEEDS.index(int(r["seed"])),
               ids[ds][r["image"]], DIRS.index((int(r["dy"]),int(r["dx"]))),
               2*(d-1)+EVENTS.index(r["transition"]))
        check(math.isnan(a[key+(0,)]), ("duplicate row",r))
        n = int(r["n"])
        dp, flip, absolute = [float(r[k]) for k in ("sum_dp","sum_flip","sum_abs")]
        check(0<=n<=208**2 and abs(dp)<=absolute+1e-10 and 0<=absolute<=n
              and flip.is_integer() and abs(flip)<=n, ("invalid pixel statistics",r))
        a[key] = (n,dp,flip)
        rows += 1
    for ds,a in cubes.items():
        check(np.isfinite(a).all(), ("missing or non-finite values",ds))
        counts = a[...,0]
        check((counts==counts[:,:1,:1]).all(), ("sites differ across methods or seeds",ds))
        check((counts.sum(-1)<=208**2).all(), ("overlapping sites",ds))
    check(rows==sum(DATASETS.values())*2*4*3*4*6, ("wrong input row count",rows))
    return cubes,rows

def contrasts(values):
    """values contains S(u, arm). All arrays share a common ordered index."""
    out = {f"S_{a}_u{u}":values[u,a] for u,a in itertools.product(GRID,ARMS)}
    for a,u in itertools.product(GRID,GRID):
        out[f"W{a}_u{u}"] = values[u,"J"+str(a)]-values[u,"D"+str(a)]
    out["T0"] = out["W0_u0"]-out["W0_u2"]
    out["Tb"] = out["W2_u2"]-out["W2_u0"]
    out["T"] = (out["T0"]+out["Tb"])/2
    return out

def estimate(ds,cube,refs,refints):
    n = DATASETS[ds]
    rng = np.random.default_rng(RANDOM_SEED)
    # Preserve the original draw order. Each resampled image multiplicity is
    # shared by both grids, all arms, seeds and metrics. Directions stay paired.
    images = rng.integers(n,size=(DRAWS,n))
    seeds = rng.integers(3,size=(DRAWS,3))
    counts = np.array([np.bincount(row,minlength=n) for row in images],dtype=np.float64)
    cube = cube.sum(axis=4)  # direction-pooled sufficient statistics
    point = {k:{} for k in METRICS}
    boot = {k:{} for k in METRICS}
    raw, tests, summary, per_seed, positive = [],[],[],[],[]
    for ui,u in enumerate(GRID):
        # Counts are common by construction and explicitly checked in collect.
        den = counts @ cube[ui,0,0,:,:,0]
        check(np.min(den)>0, (ds,u,"empty bootstrap bin"))
        for ai,arm in enumerate(ARMS):
            total = cube[ui,ai].sum(axis=1)
            check((total[:,:,0]>0).all(), (ds,u,arm,"empty full sample bin"))
            for k,met in enumerate(METRICS,1):
                rates = total[:,:,k]/total[:,:,0]
                enter = 100*rates[:,::2].mean(axis=1)
                exit_ = 100*rates[:,1::2].mean(axis=1)
                score = 50*(rates[:,1::2]-rates[:,::2]).mean(axis=1)
                check(np.max(np.abs(score-(exit_-enter)/2))<TOL, (ds,arm,met,"S identity"))
                point[met][u,arm] = score
                b = np.empty((3,DRAWS))
                for si,seed in enumerate(SEEDS):
                    x = cube[ui,ai,si,:,:,k]
                    rate = (counts @ x)/den
                    b[si] = 50*(rate[:,1::2]-rate[:,::2]).mean(axis=1)
                    row = dict(dataset=ds,metric=met,arm=arm,seed=seed,u=u,enter=enter[si],
                               exit=exit_[si],effect=score[si],pixels=int(total[si,:,0].sum()))
                    raw.append(row)
                    if u==0 and arm in ("J0","D0"):
                        ref = refs[ds,arm,seed,met]
                        err = max(abs(row[f]-float(ref[f])) for f in ("enter","exit","effect","pixels"))
                        check(err<=TOL, ("reference mismatch",row,ref,err))
                        tests.append(dict(dataset=ds,metric=met,comparison=arm,seed=seed,max_abs_diff=err))
                boot[met][u,arm] = b[seeds,np.arange(DRAWS)[:,None]].mean(axis=1)
    for met in METRICS:
        obs,draws = contrasts(point[met]),contrasts(boot[met])
        both = (obs["T0"]>0)&(obs["Tb"]>0)
        positive.append(dict(dataset=ds,metric=met,T0_positive=int((obs["T0"]>0).sum()),
                             Tb_positive=int((obs["Tb"]>0).sum()),both_positive=int(both.sum()),
                             T_positive=int((obs["T"]>0).sum()),seeds=len(SEEDS),
                             both_dataset_means_positive=int(obs["T0"].mean()>0 and obs["Tb"].mean()>0)))
        for si,seed in enumerate(SEEDS):
            per_seed.append(dict(dataset=ds,metric=met,seed=seed,
                                 **{k:v[si] for k,v in obs.items()},both_positive=int(both[si])))
        for label,values in obs.items():
            lo,hi = np.percentile(draws[label],[2.5,97.5])
            row = dict(dataset=ds,metric=met,contrast=label,mean=values.mean(),lo=lo,hi=hi,
                       positive=int((values>0).sum()),
                       **{f"seed_{s}":values[i] for i,s in enumerate(SEEDS)})
            summary.append(row)
            refname = {"S_J0_u0":"J0","S_D0_u0":"D0","W0_u0":"J0-D0"}.get(label)
            if refname:
                ref = refints[ds,refname,met]
                err = max(abs(row[f]-float(ref[f])) for f in ("mean","lo","hi","positive"))
                check(err<=TOL, ("interval mismatch",row,ref,err))
                tests.append(dict(dataset=ds,metric=met,comparison=refname,seed="paired_interval",max_abs_diff=err))
    return raw,tests,summary,per_seed,positive

def main():
    paths = [ROOT/"sums.csv",REF/"switch_sums.csv",REF/"switch_per_seed.csv",REF/"switch_intervals.csv"]
    sources = {p.name:sha(p) for p in paths}
    ids,scores,intervals = reference()
    cubes,rows = collect(read(paths[0],SUMCOLS),ids)
    tabs = {name:[] for name in ("events","reference_checks","intervals","per_seed","counts")}
    for ds in DATASETS:
        for tab,out in zip(tabs.values(),estimate(ds,cubes[ds],scores,intervals)):
            tab.extend(out)
    check([len(t) for t in tabs.values()]==[144,54,90,18,6], "output count mismatch")
    check(sources=={p.name:sha(p) for p in paths}, "source changed during analysis")
    for name,out in tabs.items():
        save(name+".csv",out)
    passed = {m:sum(r["both_dataset_means_positive"] for r in tabs["counts"] if r["metric"]==m)
              for m in METRICS}
    checks = dict(input_sha256=sources,script_sha256=sha(Path(__file__)),input_rows=rows,
                  images=DATASETS,seeds=SEEDS,paired_draws=DRAWS,bootstrap_seed=RANDOM_SEED,
                  resampling="Within each dataset draw images then seeds. Recompute pooled pixel denominators. Share draws across all arms and counting origins.",
                  units="percentage points",zero_grid_seed_reference_rows=36,zero_grid_interval_reference_rows=18,
                  reference_max_abs_error=max(r["max_abs_diff"] for r in tabs["reference_checks"]),
                  both_positive_by_metric={m:sum(r["both_positive"] for r in tabs["counts"] if r["metric"]==m) for m in METRICS},
                  datasets_with_both_means_positive_by_metric=passed,
                  directional_crossover_on_two_or_more_datasets=(passed["prob"]>=2),
                  output_sha256={f:sha(ROOT/(f+".csv")) for f in tabs})
    (ROOT/"analysis_check.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    for r in tabs["intervals"]:
        if r["contrast"] in ("T0","Tb","T"):
            print(f"{r['dataset']:12} {r['metric']:6} {r['contrast']:2} {r['mean']:+.6f} [{r['lo']:+.6f},{r['hi']:+.6f}]")
    print("Both T0 and Tb positive among 9 data x seed pairs:",checks["both_positive_by_metric"])
    print("Both means positive among 3 datasets:",passed)

if __name__ == "__main__":
    main()

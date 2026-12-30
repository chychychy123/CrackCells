"""Post hoc paired grid check. NumPy only. No inference or model changes.
python image_phase.py --review /path/to/CrackCells/review17 --out fresh_dir
Each arm/seed keeps its original dataset-level matched-recall cutoff, including ties.
"""
import argparse, csv, hashlib, json, os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

DATA = {"DeepCrack":237, "CrackForest":24, "CrackTree260":50}
PAIRS = {"JP":("In","Aux"), "LB":("Local","U"), "PB":("Aux","U"), "JB":("In","U")}
SEEDS = range(1234,1240)
BOOT_SEED = 20261217
NBOOT = 10000

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(p, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def margin(c):
    return c[...,1:].min(-1)-c[...,0]

def main(ref, out):
    out.mkdir(parents=True, exist_ok=False)
    raw = ref/"phase_ci"
    receipt = json.loads((raw/"receipt.json").read_text())
    paths = [raw/"receipt.json", ref/"phase/strata.csv", ref/"phase/operating_points.csv"]
    strata = read(paths[1])
    operating = {(r["ds"],int(r["seed"]),r["arm"]):r for r in read(paths[2])}
    summary, image, runs = [], [], []
    for ds,n in DATA.items():
        p=raw/(ds+".npz")
        paths.append(p)
        assert digest(p)==receipt[p.name]
        with np.load(p, allow_pickle=False) as z:
            ids,den=z["ids"],z["den"]
            count={arm:z[arm] for arm in ("U","Local","In","Aux")}
        assert len(set(ids))==n and den.shape==(n,16,3,2) and den.min()>0
        assert np.all(den.sum(-1)==den[:,:1].sum(-1))
        assert all(h.shape==(6,n,16,3,2) and (h>=0).all() and (h<=den).all() for h in count.values())
        assert all(np.all(h.sum(-1)==h[:,:,:1].sum(-1)) for h in count.values())
        den_sum=den.sum(0)
        fp_sum={arm:h.sum(1) for arm,h in count.items()}
        # Paired predictions, immutable cutoffs and count provenance.
        for j,seed in enumerate(SEEDS):
            ops=[operating[ds,seed,arm] for arm in count]
            for k in ("order","common","gt_sha","target_tp"):
                assert len({o[k] for o in ops})==1
            for arm,o in zip(count,ops):
                assert int(o["fp_near"])==fp_sum[arm][j,0].sum()
        seen=set()
        for r in strata:
            if r["ds"]!=ds:continue
            j,arm,a,d=int(r["seed"])-1234,r["arm"],4*int(r["r"])+int(r["c"]),int(r["d"])-1
            seen.add((j,arm,a,d))
            for k,group in enumerate(("occ","empty")):
                assert den_sum[a,d,k]==int(r["bg_"+group]) and fp_sum[arm][j,a,d,k]==int(r["fp_"+group])
        assert len(seen)==6*4*16*3
        # Use shared bootstrap indices for every arm and all 16 offsets.
        gen=np.random.default_rng(BOOT_SEED)
        I=gen.multinomial(6, np.full(6,1/6), NBOOT)/6
        K=gen.multinomial(n, np.full(n,1/n), NBOOT)/n
        for key,(a,b) in PAIRS.items():
            d=100*(count[a]-count[b])/den   # pp within each image, offset, distance, occupancy
            c=(d[...,0]-d[...,1]).mean(-1)  # equal weights at d=1,2,3
            im,seed_avg,c_all=c.mean(0),c.mean(1),c.mean((0,1))
            m=margin(im)
            second=int(c_all[1:].argmin()+1)
            # Resample full images and seeds as two crossed dimensions. Re-optimize
            # the strongest competing offset in every draw. Descriptive percentiles.
            bm=np.einsum("bs,bi,sia->ba",I,K,c,optimize=True)
            lo,hi=np.percentile(margin(bm),[2.5,97.5])
            # Single-seed per-image ties count as misses, not extra wins.
            summary.append(dict(ds=ds,pair=key,n=n,min_den=int(den.min()),wins_img=int((m>0).sum()),
                     ties_img=int((m==0).sum()),med_margin_pp=float(np.median(m)),wins_seed=int((margin(seed_avg)>0).sum()),
                     seed_img_wins=int((margin(c)>0).sum()),seed_img_trials=6*n,
                     competitor_r=second//4,competitor_c=second%4,margin_pp=margin(c_all),
                     p025_pp=lo,p975_pp=hi,mean_C00_pp=c_all[0],best_alt_C_pp=c_all[second]))
            for idx,name in enumerate(ids):
                image.append(dict(ds=ds,pair=key,id=name,margin_pp=m[idx],hit=int(m[idx]>0),
                     **{"C%d%d"%(j//4,j%4):val for j,val in enumerate(im[idx])}))
            for j,seed in enumerate(SEEDS):
                runs.append(dict(ds=ds,pair=key,seed=seed,margin_pp=margin(seed_avg[j]),
                     wins_img=int((margin(c[j])>0).sum()),ties_img=int((margin(c[j])==0).sum()),n=n,
                     **{"C%d%d"%(idx//4,idx%4):val for idx,val in enumerate(seed_avg[j])}))
    assert (len(image),len(runs),len(summary))==(1244,72,12)
    for name,o in (("images",image),("seeds",runs),("summary",summary)):
        write(out/(name+".csv"),o)
    info=dict(inputs={p.relative_to(ref).as_posix():digest(p) for p in paths},
              script=digest(Path(__file__)),outputs={p.name:digest(p) for p in sorted(out.glob("*.csv"))},
              numpy=np.__version__,draws=NBOOT,random_seed=BOOT_SEED,seeds=list(SEEDS),pairs=PAIRS)
    (out/"verification.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    for v in summary:
        print("%s %s %d/%d images  %d/%d image-seed  %.4f [%.4f, %.4f] pp"%
          tuple(v[k] for k in ("ds","pair","wins_img","n","seed_img_wins","seed_img_trials","margin_pp","p025_pp","p975_pp")))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    main(args.review,args.out)


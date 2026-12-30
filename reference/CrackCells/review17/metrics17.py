"""CrackCells clean-split post hoc metrics. CPU only, no network or checkpoint loading."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

NTEST = {"CrackForest": 24, "CrackTree260": 50, "DeepCrack": 237}
ARMS = {"U": "Base", "In": "Joint"}
SEEDS = tuple(range(1234, 1240))
METRICS = (
    "AP", "P_at_R", "R_at_R", "inFP_at_R_per_image", "outFP_at_R_per_image",
    "excessTP_at_R", "R_at_P", "P_at_P", "P_05", "R_05", "inFP_05_per_image",
    "outFP_05_per_image", "macro_F1", "clDice", "skel_recall", "skel_precision",
    "pred_cc", "gt_cc", "cc_diff", "cc_abs", "HD95", "BF1",
)

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text("utf-8-sig"))

def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def table(p, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def ratio(a, b, empty=0.):
    return float(a / b) if b else float(empty)

def curve(prob, y, occupied):
    # The three subsets form a disjoint partition. Group equal float32 scores
    # without sorting a 12-million-pixel vector of int64 permutation indices.
    pieces = [np.unique(prob[k], return_counts=True) for k in
              (y, occupied & ~y, ~occupied)]
    scores = np.unique(np.concatenate([q[0] for q in pieces]))
    check(y.size < 2**31, "int32 cumulative counts overflow")
    def cumulative(part):
        key, count = part
        val = np.zeros(scores.size, np.int32)
        val[np.searchsorted(scores, key)] = count
        return np.cumsum(val[::-1], dtype=np.int32)
    tp, inside, outside = [cumulative(q) for q in pieces]
    fp = inside + outside
    check(tp[-1] > 0 and tp[-1] + fp[-1] == y.size, "incorrect ranked pixel partition")
    return dict(score=scores[::-1], tp=tp, fp=fp, fp_in=inside)

def analyze_curve(c, target_tp, target_fp, n):
    s, tp, fp, inside = [c[k] for k in ("score", "tp", "fp", "fp_in")]
    pos = int(tp[-1])
    check(0 < target_tp <= pos, "No valid reference TP")
    h = int(np.searchsorted(tp, target_tp, side="left"))
    # Cross multiply in int64 for exact inequality, including equality.
    valid = np.flatnonzero(tp.astype(np.int64)*target_fp >= fp.astype(np.int64)*target_tp)
    j = int(valid[-1]) if valid.size else None
    inc_tp = np.diff(tp, prepend=np.int32(0))
    inc_fp = np.diff(fp, prepend=np.int32(0))
    ap = float(np.dot(inc_tp.astype(np.float64), tp/(tp+fp)) / pos)
    result = dict(AP=ap, score_levels=len(s),
                  P_at_R=float(tp[h]/(tp[h]+fp[h])), R_at_R=float(tp[h]/pos),
                  score_at_R=float(s[h]), excessTP_at_R=int(tp[h])-target_tp,
                  tieTP_at_R=int(inc_tp[h]), tieFP_at_R=int(inc_fp[h]),
                  TP_at_R=int(tp[h]), FP_at_R=int(fp[h]), inFP_at_R=int(inside[h]),
                  inFP_at_R_per_image=float(inside[h]/n),
                  outFP_at_R_per_image=float((fp[h]-inside[h])/n),
                  R_at_P=None if j is None else float(tp[j]/pos),
                  P_at_P=None if j is None else float(tp[j]/(tp[j]+fp[j])),
                  score_at_P=None if j is None else float(s[j]),
                  TP_at_P=None if j is None else int(tp[j]),
                  FP_at_P=None if j is None else int(fp[j]))
    return result

def thinning_table():
    # Bits from N, NE, E, SE, S, SW, W, NW in clockwise order.
    w = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    ok = (w.sum(1) >= 2) & (w.sum(1) <= 6) & (((~w) & np.roll(w, -1, axis=1)).sum(1) == 1)
    n, e, s, west = w[:, ::2].T
    return (ok & ~(n & e & s) & ~(e & s & west),
            ok & ~(n & e & west) & ~(n & s & west))

ZS = thinning_table()

def skeleton(mask):
    # Zhang-Suen, simultaneous deletion within each of two alternating substeps.
    x = np.pad(mask.astype(np.uint8), 1, mode="constant")
    dim = x.shape[1]
    flat = x.ravel()
    idx = np.flatnonzero(flat)
    while idx.size:
        before = idx.size
        for lookup in ZS:
            code = flat[idx-dim].copy()
            for bit, off in enumerate((1-dim, 1, dim+1, dim, dim-1, -1, -dim-1), start=1):
                code |= flat[idx+off] << bit
            remove = lookup[code]
            flat[idx[remove]] = 0
            idx = idx[~remove]
        if idx.size == before:
            break
    return x[1:-1,1:-1].astype(bool)

def features(x):
    from scipy import ndimage
    kernel = np.ones((3, 3), bool)
    edge = x & ~ndimage.binary_erosion(x, structure=kernel, border_value=0)
    return skeleton(x), int(ndimage.label(x, structure=kernel)[1]), np.argwhere(edge)

def structure(a, g, reference):
    from scipy.spatial import cKDTree
    gs, gc, gb = reference
    ps, pc, pb = features(a)
    both_empty = not len(gb) and not len(pb)
    top_p = ratio((ps & g).sum(), ps.sum(), both_empty)
    top_r = ratio((gs & a).sum(), gs.sum(), both_empty)
    if len(gb) and len(pb):
        tree_g, tree_p = cKDTree(gb), cKDTree(pb)
        pg = tree_g.query(pb, k=1)[0]
        gp = tree_p.query(gb, k=1)[0]
        hd = float(max(np.percentile(pg, 95), np.percentile(gp, 95)))
        bp = float((tree_g.query(pb, k=1, p=np.inf)[0] <= 2).mean())
        br = float((tree_p.query(gb, k=1, p=np.inf)[0] <= 2).mean())
        bf = ratio(2*bp*br, bp+br)
    else:
        hd = 0. if both_empty else float(np.hypot(g.shape[0]-1, g.shape[1]-1))
        bf = float(both_empty)
    return dict(clDice=ratio(2*top_p*top_r, top_p+top_r), skel_recall=top_r,
                skel_precision=top_p, pred_cc=pc, gt_cc=gc, cc_diff=pc-gc, cc_abs=abs(pc-gc),
                HD95=hd, BF1=bf, hd_single_empty=int(bool(len(gb)) != bool(len(pb))),
                skel_pred_n=int(ps.sum()), skel_gt_n=int(gs.sum()))

def count_by_image(mask):
    return mask.sum((1, 2), dtype=np.int64)

def load_model_result(root, ds, seed, arm, ids, y):
    family = "newseeds" if seed >= 1237 else {"U": "res18", "In": "support_audit"}[arm]
    name = f"{ds}_{arm}_{seed}"
    run = root/family/"runs"/name
    idx = read(run/"clean/index.json")
    selection = read(run/"selection.json")
    test = read(run/"test.json")
    pred = run/"clean/pred.npz"
    check(selection == read(root/family/"selection_frozen.json")[name], name+" selection")
    check(selection["steps"] == 720 and test["best_sha"] == selection["best_sha"], name+" model")
    check(test["name"] == name and test["n"] == len(ids) and
          test["clean"] == idx["macro_F1"], name+" test metadata")
    check(sha(pred) == idx["files"]["pred.npz"], name+" prediction hash")
    with np.load(pred, allow_pickle=False) as file:
        check(file["ids"].tolist() == ids, name+" test ID mismatch")
        p, ct = file["prob"], file["counts"]
    check(p.dtype == np.float32 and p.shape == y.shape and
          np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1, name+" invalid probability")
    a = p > 0.5
    counts = np.stack([count_by_image(mask) for mask in
                       (a & y, a & ~y, ~a & y, ~a & ~y)], axis=1)
    check(np.array_equal(ct, counts), name+" p>0.5 masks do not reproduce saved counts")
    tp, fp, fn, _ = counts.T
    check(np.all(tp+fn>0), "Expected foreground on every image")
    f1 = 2*tp/(2*tp+fp+fn)
    check(abs(f1.mean()-test["clean"])<1e-12, name+" F1")
    info = dict(ds=ds, seed=seed, arm=arm, method=ARMS[arm], name=name, n=len(ids),
                macro_F1=float(f1.mean()), best_step=selection["best_step"],
                common=selection["common"], order=selection["order"],
                best_sha=selection["best_sha"], pred_sha=idx["files"]["pred.npz"],
                score_source=pred.relative_to(root).as_posix())
    return info, p, a, counts

def one_pair(args):
    root, out, ds, seed = args
    t0 = time.monotonic()
    m = read(root/"data/index.json")[ds]
    raw = root/"data"/(ds+".npz")
    ids = [m["ids"][i] for i in m["test"]]
    check(len(ids) == len(set(ids)) == NTEST[ds] and sha(raw) == m["cache_sha"], ds+" data")
    with np.load(raw, allow_pickle=False) as file:
        y = file["y"][m["test"]].astype(bool)
    n = len(ids)
    check(y.shape == (n, 224, 224), ds+" shape")
    on = y.reshape(n, 56, 4, 56, 4).any((2, 4)).repeat(4, 1).repeat(4, 2)
    ref = [features(g) for g in y]
    rows, images, samples = [], [], []
    for arm in ARMS:
        row, prob, a, ct = load_model_result(root, ds, seed, arm, ids, y)
        tp, fp, fn, tn = map(int, ct.sum(axis=0))
        if arm == "U":
            bt, bf = tp, fp
        else:
            check(all(row[k]==rows[0][k] for k in ("common","order")), row["name"]+" pairing")
        inside = count_by_image(a & on & ~y)
        row.update(gt_sha=m["cache_sha"], positives=tp+fn, target_tp=bt, target_fp=bf,
                   target_R=bt/(tp+fn), target_P=bt/(bt+bf), P_05=tp/(tp+fp), R_05=tp/(tp+fn),
                   inFP_05_per_image=float(inside.mean()), outFP_05_per_image=(fp-int(inside.sum()))/n)
        c = curve(prob, y, on)
        row.update(analyze_curve(c, bt, bf, n))
        file = out/"curves"/(row["name"]+".npz")
        np.savez_compressed(file, **c, positives=np.int64(tp+fn))
        row["curve_sha"] = sha(file)
        # Direct threshold recalc checks the PR table using the original pixels.
        matched = prob >= row["score_at_R"]
        mt, mf, mi = [count_by_image(k) for k in (matched & y, matched & ~y, matched & on & ~y)]
        check((mt.sum(), mf.sum(), mi.sum()) == (row["TP_at_R"],row["FP_at_R"],row["inFP_at_R"]),
              row["name"]+" recall operating point")
        if row["score_at_P"] is not None:
            hit = prob >= row["score_at_P"]
            check(((hit & y).sum(), (hit & ~y).sum()) == (row["TP_at_P"],row["FP_at_P"]),
                  row["name"]+" precision operating point")
            del hit
        k05 = int((c["score"] > 0.5).sum())-1
        check(k05 >= 0 and (c["tp"][k05], c["fp"][k05]) == (tp, fp), row["name"]+" PR check")
        for target in range(1, 101):
            j = np.searchsorted(c["tp"], ((tp+fn)*target+99)//100)
            samples.append(dict(ds=ds,seed=seed,arm=arm,target_R=target/100,
                                recall=float(c["tp"][j]/(tp+fn)),
                                precision=float(c["tp"][j]/(c["tp"][j]+c["fp"][j])),
                                inFP_per_image=float(c["fp_in"][j]/n),
                                score=float(c["score"][j])))
        group = []
        for i, key in enumerate(ids):
            b, f, missed, neg = map(int, ct[i])
            entry = dict(ds=ds,seed=seed,arm=arm,id=key,tp=b,fp=f,fn=missed,tn=neg,
                         F1=2*b/(2*b+f+missed),inFP_05=int(inside[i]),
                         tp_at_R=int(mt[i]),fp_at_R=int(mf[i]),inFP_at_R=int(mi[i]))
            entry.update(structure(a[i],y[i],ref[i]))
            group.append(entry)
        images.extend(group)
        for metric in ("clDice","skel_recall","skel_precision","pred_cc","gt_cc","cc_diff",
                       "cc_abs","HD95","BF1"):
            row[metric] = float(np.mean([v[metric] for v in group]))
        row["hd_single_empty"] = sum(v["hd_single_empty"] for v in group)
        rows.append(row)
        del c, prob, a, matched
    print(ds,seed,"paired",round(time.monotonic()-t0,2),"seconds",flush=True)
    return rows, images, samples

def summarize(rows):
    paired, summary = [], []
    for ds in NTEST:
        pairs = {seed:{v["arm"]:v for v in rows if v["ds"]==ds and v["seed"]==seed} for seed in SEEDS}
        for seed, pair in pairs.items():
            x = dict(ds=ds,seed=seed)
            for metric in METRICS:
                u, j = pair["U"][metric], pair["In"][metric]
                x[metric] = None if u is None or j is None else j-u
            paired.append(x)
        for metric in METRICS:
            cells = [(q["U"][metric],q["In"][metric]) for q in pairs.values()]
            available = [(u,j) for u,j in cells if u is not None and j is not None]
            r = dict(ds=ds,metric=metric,n_pairs=len(available))
            if available:
                u,j = np.array(available,dtype=float).T
                d = j-u
                r.update(base_mean=float(u.mean()),base_sd=float(u.std(ddof=1)) if len(u)>1 else None,
                         joint_mean=float(j.mean()),joint_sd=float(j.std(ddof=1)) if len(j)>1 else None,
                         delta=float(d.mean()),delta_sd=float(d.std(ddof=1)) if len(d)>1 else None,
                         positive=int((d>0).sum()),zero=int((d==0).sum()),negative=int((d<0).sum()))
            else:
                r.update({k:None for k in ("base_mean","base_sd","joint_mean","joint_sd",
                                            "delta","delta_sd","positive","zero","negative")})
            summary.append(r)
    return paired, summary

DEFINITIONS = {
    "scope":"Post hoc diagnostics from clean test predictions. No training, inference or deployment threshold tuning.",
    "paired":"Each dataset and seed uses Base (U) and Joint (In). Paired differences are Joint minus Base. Sample SD over seeds. Positive means numerically larger.",
    "curves":"Each NPZ stores unique float32 score levels, descending, and inclusive TP, FP, FP_in counts at p >= score. The implicit empty point has recall 0. First term of AP uses TP_prev=0.",
    "AP":"All pixels pooled per dataset, seed and arm. Sum precision times recall increments across all distinct scores, including full ties. No interpolation or trapezoids.",
    "fixed":"p > 0.5. P_05 and R_05 are pooled. macro_F1, BF1 and shape metrics are image means. All ratios are in [0,1].",
    "P_at_R":"Target for each pair is pooled Base recall at p>0.5. Both arms use their highest observed score reaching the target, with all ties. excessTP_at_R is how many extra TP are admitted. On a plateau Base may differ from P_05.",
    "R_at_P":"Target is pooled Base precision at p>0.5. Both arms take maximum recall over all distinct score groups with precision >= target. Lowest qualifying score resolves equal recall. Missing if unreachable. No interpolation. These are diagnostic operating points.",
    "inFP":"Foreground-free pixels predicted positive inside a 4x4 cell containing at least one GT-positive pixel, grid anchored at top left. Per-image counts average over all test images.",
    "clDice":"Harmonic mean of skel_precision and skel_recall per image. Hard Zhang-Suen thinning with zero exterior. skel_precision is the fraction of predicted skeleton in GT, skel_recall the fraction of GT skeleton in prediction. Empty skeleton gets zero fraction unless both masks empty, then one.",
    "cc_abs":"Absolute difference in 8-connected foreground component counts, per image. cc_diff is prediction minus GT.",
    "HD95":"Maximum of the two directed 95th-percentile Euclidean nearest boundary distances in 224-grid pixels. Boundary is mask minus 3x3 erosion with zero exterior. Both masks empty gives 0, one empty uses 223*sqrt(2) and is counted separately.",
    "BF1":"Harmonic mean of boundary precision and recall, Chebyshev tolerance 2 pixels. Both empty gives one.",
}

def main():
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="directory containing data and run families")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"metrics")
    parser.add_argument("--workers", type=int, choices=(1,2,3,4), default=2)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), "Refusing to overwrite prior results. Specify --out with a new directory.")
    (out/"curves").mkdir()
    write(out/"definitions.json", DEFINITIONS)
    tasks = [(root,out,ds,seed) for ds in NTEST for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(one_pair,tasks))
    rows, images, samples = [[v for portion in parts for v in portion[i]] for i in range(3)]
    check(len(rows)==36 and len(images)==3732 and len(samples)==3600, "missing output")
    paired, summary = summarize(rows)
    for name, data in (("runs",rows), ("images",images), ("pr_sample",samples),
                       ("paired",paired), ("summary",summary)):
        table(out/(name+".csv"), data)
    write(out/"summary.json",summary)
    receipt = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                   script_sha=sha(Path(__file__).resolve()),index_sha=sha(root/"data/index.json"),
                   seeds=list(SEEDS),datasets=NTEST,run_count=len(rows),image_rows=len(images),
                   workers=args.workers,seconds=time.monotonic()-start,
                   hd_single_empty=sum(v["hd_single_empty"] for v in rows),
                   files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    write(out/"complete.json",receipt)
    print("Complete",len(rows),"runs",len(images),"image rows",round(receipt["seconds"],2),"s",flush=True)

if __name__ == "__main__":
    main()

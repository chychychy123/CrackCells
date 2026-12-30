"""Usage: python analyze.py ROOT OUTDIR. CPU analysis of saved validation predictions."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = {"DeepCrack": (240, 60), "CrackForest": (75, 19), "CrackTree260": (168, 42)}
ARMS = ("B", "P", "J0", "J2", "D0", "D2")
SEEDS = (1240, 1241, 1242)
PHASES = [(r, c) for r in range(4) for c in range(4)]
# (0,0) and (2,2) are entries 0 and 10, respectively.
POS = (0, 10)
PAIRS = ("J0-P", "J2-P", "D0-P", "D2-P", "J0-D0", "J2-D2")
SCORES = PAIRS + ("P-B", "J0-B", "J2-B", "D0-B", "D2-B", "J2-J0", "D2-D0")
REPS, DRAW_SEED = 10000, 20261220


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validation(path, ds):
    n, nv = SPLITS[ds]
    with np.load(path, allow_pickle=False) as z:
        require(int(z["n"]) == n, ds)
        y, ids = z["y"], z["ids"].tolist()
    require(y.shape == (n + nv, 224, 224) and y.dtype == np.bool_, ds)
    require(len(set(ids)) == len(ids) == len(y), ds)
    require(y[n:].any((1, 2)).all(), ds)
    return y[n:], ids[n:]


def occupancy(y, r, c):
    """A cell starts at (r+4i,c+4j) for integer i,j. Clip at the frame."""
    n, h, w = y.shape
    top, left = (-r) % 4, (-c) % 4
    z = np.pad(y, ((0, 0), (top, (-h-top) % 4), (left, (-w-left) % 4)))
    cells = z.reshape(n, z.shape[1]//4, 4, z.shape[2]//4, 4).any((2, 4))
    return cells.repeat(4, 1).repeat(4, 2)[:, top:top+h, left:left+w]


def strata(y):
    reached = y
    dist = np.zeros(y.shape, np.uint8)
    for d in (1, 2, 3):
        # One 3x3 dilation via separable 1-D maximum filters.
        v = reached.copy()
        v[:, 1:] |= reached[:, :-1]
        v[:, :-1] |= reached[:, 1:]
        b = v.copy()
        b[:, :, 1:] |= v[:, :, :-1]
        b[:, :, :-1] |= v[:, :, 1:]
        dist[b & ~reached] = d
        reached = b
    near = np.flatnonzero(dist)
    image = near // (y.shape[1] * y.shape[2])
    di = dist.ravel()[near]
    labels = []
    for r, c in PHASES:
        mask = occupancy(y, r, c)
        require(mask[y].all() and not (mask & ~reached).any(), "occupancy outside band")
        labels.append(6*image + 2*(di-1) + (~mask.ravel()[near]))
    labels = np.stack(labels)
    pop = histogram(labels, len(y))
    require(pop.min() > 0 and (pop.sum(-1) == pop[:, :1].sum(-1)).all(), "denominators")
    w = np.bincount(di, minlength=4)[1:] / len(near)
    return near, labels, pop, w


def histogram(labels, n):
    # [image, phase, distance, occupied/empty]
    return np.stack([np.bincount(k, minlength=6*n).reshape(n, 3, 2)
                     for k in labels], axis=1)


def scores(p, y, target):
    """Exact pooled AP. Only levels containing positives increment recall."""
    levels, group = np.unique(p[y], return_counts=True)
    all_scores = np.sort(p.ravel())
    tp = np.cumsum(group[::-1])[::-1]
    offered = p.size - np.searchsorted(all_scores, levels, side="left")
    ap = float(np.dot(group.astype(float), tp / offered) / tp[0])
    require(0 < target <= tp[0], "invalid Base recall anchor")
    k = len(tp)-1-int(np.searchsorted(tp[::-1], target, side="left"))
    cut = levels[k]
    actual, strict = int(tp[k]), int(tp[k]-group[k])
    require(strict < target <= actual, "threshold tie rule")
    pos = int(tp[0])
    return dict(AP=ap, positives=pos, target_tp=target, target_recall=target/pos,
                threshold=float(cut), strict_tp=strict, tie_tp=actual-strict,
                tp_at_R=actual, fp_at_R=int(offered[k]-actual), recall_at_R=actual/pos,
                excess_tp=actual-target, overshoot_pp=100*(actual-target)/pos)


def load_run(path, ids, y):
    with np.load(path, allow_pickle=False) as z:
        p, counts = z["prob"], z["counts"]
        require(z["ids"].tolist() == ids, f"ID order {path}")
    require(p.dtype == np.float32 and p.shape == y.shape and 0 <= p.min() <= p.max() <= 1, path)
    pred = p > .5
    expected = np.stack([k.sum((1, 2)) for k in
                         (pred & y, pred & ~y, ~pred & y, ~pred & ~y)], axis=1)
    require(np.array_equal(counts, expected), f"threshold counts {path}")
    tp, fp, fn, _ = expected.T
    return p, expected, 2*tp/(2*tp+fp+fn)


def contrast(fp_delta, population, weights):
    rate = fp_delta / population
    side = (rate * weights[:, None]).sum(-2) * 100
    return side[..., 0]-side[..., 1], side


def primary(c0, c2):
    # Last axis contains the two pre-specified reference offsets.
    g0 = c0[..., 0]-c0[..., 1]
    g2 = c2[..., 1]-c2[..., 0]
    return np.stack((g0, g2, (g0+g2)/2), axis=-1)


def draws(n):
    rng = np.random.default_rng(DRAW_SEED)
    k = len(SEEDS)
    s = rng.multinomial(k, np.full(k, 1/k), size=REPS) / k
    im = rng.multinomial(n, np.full(n, 1/n), size=REPS).astype(float)
    return (s[:, :, None]*im[:, None, :]).reshape(REPS, k*n), im


def stats(x, boot=None):
    v = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)),
             positive=int((x > 0).sum()), negative=int((x < 0).sum()))
    if boot is not None:
        v["lo"], v["hi"] = map(float, np.percentile(boot, [2.5, 97.5]))
    return v


def study(root, ds, tables):
    path = root/"data"/(ds+".npz")
    y, ids = validation(path, ds)
    n = len(ids)
    near, labels, pop, w = strata(y)
    fp = {a: [] for a in ARMS}
    F1, AP = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            file = root/"runs"/f"{ds}_{arm}_{seed}"/"pred.npz"
            p, counts, f1 = load_run(file, ids, y)
            if arm == "B":
                target = int(counts[:, 0].sum())
            op = scores(p, y, target)
            matched = p >= op["threshold"]
            require((matched & y).sum() == op["tp_at_R"] and
                    (matched & ~y).sum() == op["fp_at_R"], "matched counts")
            if arm == "B":
                require(np.array_equal((p > .5) & y, matched & y), "Base positive-set check")
            bins = histogram(labels[:, matched.ravel()[near]], n)
            require((bins <= pop).all() and (bins.sum(-1) == bins[:, :1].sum(-1)).all(),
                    "FP count changed across offsets")
            F1[arm].append(f1)
            AP[arm].append(op["AP"])
            fp[arm].append(bins)
            key = dict(dataset=ds, seed=seed, arm=arm)
            tables["runs"].append(dict(**key, F1=f1.mean(), **op, pred_sha256=sha(file)))
            for i, name in enumerate(ids):
                tp, f, fn, tn = counts[i]
                tables["images"].append(dict(**key, image=name, tp=tp, fp=f, fn=fn, tn=tn,
                                             F1=f1[i]))
                for j, (r, c) in enumerate(PHASES):
                    for d in range(3):
                        no, ne = pop[i, j, d]
                        fo, fe = bins[i, j, d]
                        tables["strata"].append(dict(**key, image=name, r=r, c=c, d=d+1,
                                                     bg_occ=no, bg_empty=ne, fp_occ=fo, fp_empty=fe))
    combined, images = draws(n)
    out = dict(nval=n, data_sha256=sha(path), weights=w.tolist(),
               arms={}, differences={}, positions={})
    for a in ARMS:
        F1[a] = np.array(F1[a])
        AP[a] = np.array(AP[a])
        fp[a] = np.array(fp[a])
        out["arms"][a] = dict(F1=stats(F1[a].mean(1)), AP=stats(AP[a]))
    for pair in SCORES:
        a, b = pair.split("-")
        delta = 100*(F1[a]-F1[b])
        boot = (combined @ delta.ravel())/n
        f = stats(delta.mean(1), boot)
        ap = stats(100*(AP[a]-AP[b]))
        out["differences"][pair] = dict(F1_pp=f, AP_pp=ap)
        tables["differences"].append(dict(dataset=ds, contrast=pair, F1_pp=f["mean"],
            F1_lo=f["lo"], F1_hi=f["hi"], F1_sd=f["sd"], F1_wins=f["positive"],
            AP_pp=ap["mean"], AP_sd=ap["sd"], AP_wins=ap["positive"]))
    c_by_pair, bootstrap = {}, {}
    for pair in PAIRS:
        a, b = pair.split("-")
        delta = fp[a]-fp[b]
        c, side = contrast(delta.sum(1), pop.sum(0), w)
        c_by_pair[pair] = c
        t = 0 if a.endswith("0") else 10
        other = np.delete(c, t, axis=1)
        strict = c[:, t] < other.min(1)
        out["positions"][pair] = dict(r=PHASES[t][0], c=PHASES[t][1],
            strict_min_seeds=int(strict.sum()),
            strict_min_mean=bool(c[:, t].mean() < other.mean(0).min()),
            margin_vs_other15_pp=stats(c[:, t]-other.mean(1)))
        for j, (r, col) in enumerate(PHASES):
            key = dict(dataset=ds, contrast=pair, r=r, c=col)
            for k, seed in enumerate(SEEDS):
                tables["phase"].append(dict(**key, seed=seed, occupied_pp=side[k, j, 0],
                    empty_pp=side[k, j, 1], C_pp=c[k, j], designated=int(j == t),
                    strict_min=int(c[k, j] < np.delete(c[k], j).min())))
            tables["phase_summary"].append(dict(**key, mean_pp=c[:, j].mean(),
                sd_pp=c[:, j].std(ddof=1), designated=int(j == t),
                strict_min_seeds=int((c[:, j] < np.delete(c, j, axis=1).min(1)).sum())))
        if pair in ("J0-D0", "J2-D2"):
            # Resample images and training seeds, not grid cells or pixels.
            # Keep all cutoffs and the original distance weights fixed.
            num = combined @ delta[:, :, list(POS)].reshape(len(SEEDS)*n, -1)
            den = images @ pop[:, list(POS)].reshape(n, -1)
            bootstrap[pair] = contrast(num.reshape(REPS, 2, 3, 2),
                                       den.reshape(REPS, 2, 3, 2), w)[0]
    effect = primary(c_by_pair["J0-D0"][:, POS], c_by_pair["J2-D2"][:, POS])
    reps = primary(bootstrap["J0-D0"], bootstrap["J2-D2"])
    fields = ("gap0_pp", "gap2_pp", "effect_pp")
    for seed, row in zip(SEEDS, effect):
        tables["primary"].append(dict(dataset=ds, seed=seed, **dict(zip(fields, row))))
    passed = bool((effect.mean(0)[:2] < 0).all())
    out["primary"] = dict(direction_pass=passed,
        **{f: stats(effect[:, i], reps[:, i]) for i, f in enumerate(fields)})
    tables["primary_summary"].append(dict(dataset=ds, direction_pass=int(passed),
        **{f+"_"+k: out["primary"][f][k] for f in fields for k in ("mean", "sd", "lo", "hi")}))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("outdir", type=Path)
    a = parser.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    require(not any(a.outdir.iterdir()), "use an empty output directory")
    tables = {k: [] for k in ("runs", "images", "strata", "differences", "phase",
                              "phase_summary", "primary", "primary_summary")}
    summary = dict(analysis_sha256=sha(Path(__file__)), numpy=np.__version__, seeds=SEEDS,
        units="F1 and AP in [0,1]. Contrasts, deltas and overshoot in percentage points.",
        scope="Fixed-step validation only. F1 per image at p>0.5, AP pooled per seed with ties.",
        matched="Smallest positive score among the Base p>0.5 TP count of highest-ranked positives. Include all score ties.",
        strata="Clipped cells start at (r+4i,c+4j). Distances 1..3 are Chebyshev. Counts at matched recall.",
        C="Occupied minus empty change in FPR averaged over distances with pooled near-background weights.",
        primary_rule="For each dataset require both seed-mean gaps <0: C_J0-D0(00)-C_J0-D0(22), C_J2-D2(22)-C_J2-D2(00). Effect is half their sum. At least two datasets must pass.",
        bootstrap=dict(draws=REPS, seed=DRAW_SEED, method="Paired crossed seed x image, 2.5 and 97.5 percentiles. Fixed thresholds and distance weights. Reinitialize RNG per dataset."),
        datasets={})
    for ds in SPLITS:
        result = study(a.root, ds, tables)
        summary["datasets"][ds] = result
        print(ds, result["primary"], flush=True)
    n_pass = sum(d["primary"]["direction_pass"] for d in summary["datasets"].values())
    summary.update(passed_datasets=n_pass, direction_pass=n_pass >= 2)
    summary["files"] = {}
    for name, rows in tables.items():
        path = a.outdir/(name+".csv")
        table(path, rows)
        summary["files"][path.name] = dict(rows=len(rows), sha256=sha(path))
    (a.outdir/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")
    print("Direction criterion:", n_pass, "of 3 datasets", flush=True)


if __name__ == "__main__":
    main()

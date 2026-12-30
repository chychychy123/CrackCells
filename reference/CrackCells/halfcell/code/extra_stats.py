"""python -B code/extra_stats.py . external_results

One fixed target collection, three fixed sources, crossed seed x target image
draws. Read only stored predictions. No model, GPU or checkpoint loading.
"""
import argparse
import json
from pathlib import Path

import analyze as a
import numpy as np


SOURCES = tuple(a.SPLITS)
COMPARISONS = ("J0-B", "J0-D0", "J2-D2")
PHASE_COMPARISONS = COMPARISONS[1:]
GAPS = ("gap0_pp", "gap2_pp", "effect_pp")


def target(root):
    path = root/"data"/"Masonry.npz"
    with np.load(path, allow_pickle=False) as z:
        y, ids = z["y"], z["ids"].tolist()
        a.require(int(z["n"]) == 0, "target fitting prohibited")
    a.require(y.shape == (100, 224, 224) and y.dtype == np.bool_, "Masonry masks")
    a.require(ids == [f"masonry_crack_{i:03d}" for i in range(1, 101)], "target IDs")
    a.require(y.any((1, 2)).all(), "empty target mask")
    digest = a.sha(path)
    manifest = path.with_suffix(".json")
    if manifest.is_file():
        a.require(json.loads(manifest.read_text("utf-8-sig"))["sha"] == digest, "input SHA")
    return y, ids, digest


def groups(y):
    """Unlike the source sets, individual images can lack some groups."""
    n = len(y)
    reached = y
    d = np.zeros(y.shape, np.uint8)
    for j in (1, 2, 3):
        v = np.pad(reached, ((0, 0), (1, 1), (1, 1)))
        z = np.zeros_like(y)
        for r in range(3):
            for c in range(3):
                z |= v[:, r:r+224, c:c+224]
        d[z & ~reached] = j
        reached = z
    near = np.flatnonzero(d)
    img = near // (224*224)
    dist = d.ravel()[near]
    w = np.bincount(dist, minlength=4)[1:] / len(near)
    labels = []
    for r, c in a.PHASES:
        m = a.occupancy(y, r, c)
        a.require(m[y].all() and not (m & ~reached).any(), "invalid partition")
        labels.append(6*img + 2*(dist-1) + (~m.ravel()[near]))
    labels = np.stack(labels)
    pop = a.histogram(labels, n)
    a.require((pop.sum(-1) == pop[:, :1].sum(-1)).all(), "phase marginal mismatch")
    a.require(pop.sum(0).min() > 0, "empty pooled group")
    return near, labels, pop, w


def predictions(root, source, seed, arm, y, ids, digest):
    name = f"{source}_{arm}_{seed}"
    path = root/"external"/name/"pred.npz"
    sha = a.sha(path)
    rec = path.with_name("complete.json")
    weight = ""
    if rec.is_file():
        info = json.loads(rec.read_text("utf-8-sig"))
        a.require(info["name"] == name and info["sha"] == sha and
                  info["input"] == digest and info["examples"] == len(ids), name)
        weight = info["weight"]
        ckpt = root/"runs"/name/"complete.json"
        if ckpt.is_file():
            run = json.loads(ckpt.read_text("utf-8-sig"))
            a.require(run["steps"] == 720 and run["files"]["last.pt"] == weight, name)
    p, ct, f1 = a.load_run(path, ids, y)
    return p, ct, f1, sha, weight


def measure(root, source, target_data, grouping, tables):
    y, ids, digest = target_data
    near, labels, pop, w = grouping
    n = len(ids)
    f1, ap, fp = ({k: [] for k in a.ARMS} for _ in range(3))
    for seed in a.SEEDS:
        anchor = None
        for arm in a.ARMS:
            p, ct, f, sha, weight = predictions(root, source, seed, arm, y, ids, digest)
            if arm == "B":
                anchor = int(ct[:, 0].sum())
            # One score cutoff per model for the spatial endpoint only.
            # F1 always uses p>.5. AP uses all tied score levels.
            op = a.scores(p, y, anchor)
            mask = p >= op["threshold"]
            a.require((mask & y).sum() == op["tp_at_R"] and
                      (mask & ~y).sum() == op["fp_at_R"], "matched recall counts")
            bins = a.histogram(labels[:, mask.ravel()[near]], n)
            a.require((bins <= pop).all() and (bins.sum(-1) == bins[:, :1].sum(-1)).all(),
                      "phase FP mismatch")
            f1[arm].append(f)
            ap[arm].append(op["AP"])
            fp[arm].append(bins)
            key = dict(source=source, arm=arm, seed=seed)
            tables["runs"].append(dict(**key, F1=f.mean(), **op,
                                       pred_sha256=sha, weight_sha256=weight))
            for i, image in enumerate(ids):
                tp, false, fn, tn = ct[i]
                tables["images"].append(dict(**key, image=image, tp=tp, fp=false, fn=fn,
                                             tn=tn, F1=f[i]))
    return tuple({k: np.array(v) for k, v in grouped.items()} for grouped in (f1, ap, fp))


def scores(source, f1, ap, draws, tables):
    # Axes: source x seed x target image, or source x seed for AP.
    n = f1["B"].shape[2]
    out = dict(arms={}, differences={})
    for arm in a.ARMS:
        f = a.stats(f1[arm].mean(-1).ravel())
        p = a.stats(ap[arm].ravel())
        out["arms"][arm] = dict(F1=f, AP=p)
        tables["arms"].append(dict(source=source, arm=arm, F1=f["mean"], F1_sd=f["sd"],
                                   AP=p["mean"], AP_sd=p["sd"]))
    for pair in COMPARISONS:
        lhs, rhs = pair.split("-")
        delta = 100*(f1[lhs] - f1[rhs])
        # Average the sources once. Do not independently draw targets by source.
        boot = (draws @ delta.mean(0).ravel()) / n
        per_pair = delta.mean(-1).ravel()
        f = a.stats(per_pair, boot)
        f["pairs"] = len(per_pair)
        p = a.stats((100*(ap[lhs]-ap[rhs])).ravel())
        out["differences"][pair] = dict(F1_pp=f, AP_pp=p)
        tables["differences"].append(dict(source=source, contrast=pair, F1_pp=f["mean"],
            F1_lo=f["lo"], F1_hi=f["hi"], F1_sd=f["sd"], F1_wins=f["positive"],
            pairs=f["pairs"], AP_pp=p["mean"], AP_sd=p["sd"], AP_wins=p["positive"]))
        if source != "equal_sources":
            for k, seed in enumerate(a.SEEDS):
                tables["paired"].append(dict(source=source, contrast=pair, seed=seed,
                    F1_pp=per_pair[k], AP_pp=100*(ap[lhs][0,k]-ap[rhs][0,k])))
    return out


def spatial(source, fp, grouping, draws, den, tables):
    _, _, pop, w = grouping
    c, reps, pos = [], [], {}
    for pair, t in zip(PHASE_COMPARISONS, a.POS):
        lhs, rhs = pair.split("-")
        d = fp[lhs] - fp[rhs]
        curve, sides = a.contrast(d.sum(1), pop.sum(0), w)
        c.append(curve[:, a.POS])
        num = draws @ d[:, :, list(a.POS)].reshape(draws.shape[1], -1)
        reps.append(a.contrast(num.reshape(a.REPS, 2, 3, 2), den[:, a.POS], w)[0])
        pos[pair] = dict(strict_min_seeds=int((curve[:, t] <
                         np.delete(curve, t, axis=1).min(1)).sum()))
        for j, (r, col) in enumerate(a.PHASES):
            key = dict(source=source, contrast=pair, r=r, c=col, designated=int(j==t))
            strict = curve[:, j] < np.delete(curve, j, axis=1).min(1)
            tables["phase_summary"].append(dict(**key, mean_pp=curve[:, j].mean(),
                sd_pp=curve[:, j].std(ddof=1), strict_min_seeds=int(strict.sum())))
            for k, seed in enumerate(a.SEEDS):
                tables["phase"].append(dict(**key, seed=seed, occupied_pp=sides[k,j,0],
                    empty_pp=sides[k,j,1], C_pp=curve[k,j], strict_min=int(strict[k])))
    raw, boot = a.primary(*c), a.primary(*reps)
    for seed, row in zip(a.SEEDS, raw):
        tables["gaps"].append(dict(source=source, seed=seed, **dict(zip(GAPS, row))))
    return raw, boot, pos


def gap_stats(source, raw, boot, tables):
    result = {k: a.stats(raw[:, j], boot[:, j]) for j, k in enumerate(GAPS)}
    tables["gap_summary"].append(dict(source=source,
        **{k+"_"+s: result[k][s] for k in GAPS for s in ("mean", "sd", "lo", "hi")}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    root, out = args.root, args.outdir
    out.mkdir(exist_ok=True, parents=True)
    a.require(not any(out.iterdir()), "use an empty output directory")
    data = target(root)
    y, ids, digest = data
    grouping = groups(y)
    _, _, pop, w = grouping
    combined, image_draws = a.draws(len(ids))
    den = (image_draws @ pop.reshape(len(ids), -1)).reshape(a.REPS, 16, 3, 2)
    a.require(den.min() > 0, "empty pooled bootstrap denominator")
    empty = [dict(image=ids[i], r=int(j//4), c=int(j%4), d=int(d+1),
                  group=("occupied", "empty")[k]) for i, j, d, k in np.argwhere(pop == 0)]
    summary = dict(target="Masonry", n_images=len(ids), data_sha256=digest,
        code_sha256=a.sha(Path(__file__)), helpers_sha256=a.sha(Path(a.__file__)),
        numpy=np.__version__, seeds=a.SEEDS,
        scope="One shared external target, fixed sources, update 720, no target fitting.",
        units="F1 per image at p>.5 and tied pooled AP on [0,1]. Differences in percentage points.",
        primary_rule="J0 minus B macro F1, equal weight per source and seed.",
        secondary_rule="Spatial C compares Jt to Dt at pooled Base recall. Highest attaining threshold per source and seed, ties included. Gaps compare the designated phase to the other half-cell phase. Effect is their half sum.",
        bootstrap=dict(draws=a.REPS, seed=a.DRAW_SEED, method="Fixed cutoffs and distance weights, fixed sources. One crossed seed and image sample shared across all arms and sources. Percentile 2.5 and 97.5. SD uses source-seed pairs, descriptive only."),
        weights=w.tolist(), empty_image_strata=empty, minimum_pooled_denominator=int(pop.sum(0).min()),
        minimum_resampled_denominator=int(den.min()), sources={})
    tables = {k: [] for k in ("runs", "images", "arms", "paired", "differences", "phase",
                              "phase_summary", "gaps", "gap_summary")}
    all_f, all_p, all_gaps, all_reps = [], [], [], []
    for source in SOURCES:
        f1, ap, fp = measure(root, source, data, grouping, tables)
        all_f.append(f1)
        all_p.append(ap)
        entry = scores(source, {k: v[None] for k, v in f1.items()},
                       {k: v[None] for k, v in ap.items()}, combined, tables)
        raw, boot, positions = spatial(source, fp, grouping, combined, den, tables)
        entry["secondary"] = gap_stats(source, raw, boot, tables)
        entry["positions"] = positions
        all_gaps.append(raw)
        all_reps.append(boot)
        summary["sources"][source] = entry
        print(source, entry["differences"]["J0-B"]["F1_pp"], flush=True)
    def stack(data):
        return {k: np.stack([x[k] for x in data]) for k in a.ARMS}
    overall = scores("equal_sources", stack(all_f), stack(all_p), combined, tables)
    overall["secondary"] = gap_stats("equal_sources", np.concatenate(all_gaps),
                                     np.mean(all_reps, axis=0), tables)
    summary["overall"] = overall
    summary["primary"] = overall["differences"]["J0-B"]["F1_pp"]
    summary["files"] = {}
    a.require(len(tables["runs"]) == 54 and len(tables["images"]) == 5400 and
              len(tables["phase"]) == 288, "incomplete external analysis")
    for key, rows in tables.items():
        path = out/(key+".csv")
        a.table(path, rows)
        summary["files"][path.name] = dict(rows=len(rows), sha256=a.sha(path))
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                  encoding="utf-8")
    print("J0-B, pp", summary["primary"], flush=True)


if __name__ == "__main__":
    main()

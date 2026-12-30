"""Run python -B halfcell/code/verify_light.py from the merged source and data bundle.

Read-only verification from counts, with no imports from the experiment code.
AP is checked from the recorded run scores, not recomputed from pixel rankings.
With *_ranks present, both thresholded and rank-based contrasts are rebuilt
from per-image sums. Without them, the external spatial checks start from the
two rates in phase.csv and only external F1 intervals can be recalculated.
"""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SETS = ("DeepCrack", "CrackForest", "CrackTree260")
GAP_KEYS = ("gap0_pp", "gap2_pp", "effect_pp")
NBOOT = 10000


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def same(actual, expected, label):
    if not np.allclose(actual, expected, atol=2e-9, rtol=0):
        raise ValueError(f"{label}: {actual} vs {expected}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_manifest(base):
    manifest = read(base/"sha.json")
    for name, digest in manifest.items():
        p = base/name
        check(base in p.resolve().parents, name)
        check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, name)
    return len(manifest)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def compare_stats(values, item, label, boot=None):
    v = values.ravel()
    same(v.mean(), item["mean"], label)
    if len(v) > 1:
        same(v.std(ddof=1), item["sd"], label)
    else:
        check(item["sd"] is None, label)
    check(int((v > 0).sum()) == item["positive"] and int((v < 0).sum()) == item["negative"], label)
    if boot is not None:
        same(np.percentile(boot, [2.5, 97.5]), [item["lo"], item["hi"]], label+" interval")


def sampled_counts(k, n):
    rng = np.random.default_rng(20261220)
    a = rng.multinomial(k, np.full(k, 1/k), NBOOT)/float(k)
    b = rng.multinomial(n, np.full(n, 1/n), NBOOT).astype(float)
    return a, b


def receipt(work, seed, arm, source, external, resize):
    folder = ROOT/"resize" if resize else ROOT
    name = f"{source}_{arm}_{seed}"
    path = folder/("external" if external else "runs")/name/"complete.json"
    if resize and not path.is_file():
        return
    meta = read(path)
    if external:
        check(work["pred_sha256"] == meta["sha"] and work["weight_sha256"] == meta["weight"], name)
        check(meta["weight"] == read(ROOT/"runs"/name/"complete.json")["files"]["last.pt"], name)
    else:
        check(work["pred_sha256"] == meta["files"]["pred.npz"] and meta["steps"] == 720, name)
        same(float(work["F1"]), meta["terminal_val"], name)


def scores(f1, ap, entry, mult, names, rows_diff):
    # f1[arm] indexes source, seed and target image. Resampling acts only
    # on the last two axes, identically for all arms and all fixed sources.
    sw, iw = mult
    report = {}
    for arm in f1:
        f = f1[arm].mean(-1)
        compare_stats(f, entry["arms"][arm]["F1"], arm+" F1")
        compare_stats(ap[arm], entry["arms"][arm]["AP"], arm+" AP")
    primary = None
    for pair, rec in entry["differences"].items():
        a, b = pair.split("-")
        paired = 100*(f1[a]-f1[b])
        per_seed = paired.mean(-1)
        boot = np.einsum("bs,bn,sn->b", sw, iw, paired.mean(0))/iw.shape[1]
        compare_stats(per_seed, rec["F1_pp"], pair+" F1", boot)
        compare_stats(100*(ap[a]-ap[b]), rec["AP_pp"], pair+" AP")
        row = rows_diff[names, pair]
        same([per_seed.mean(), int((per_seed > 0).sum()), *np.percentile(boot, [2.5, 97.5])],
             [float(row[k]) for k in ("F1_pp", "F1_wins", "F1_lo", "F1_hi")], pair)
        if pair == "J0-B":
            primary = per_seed, boot
        if pair in ("J0-B", "J0-D0", "J2-D2"):
            report[pair] = round(float(per_seed.mean()), 6)
    check(primary is not None, names)
    report["J0-B_wins"] = int((primary[0] > 0).sum())
    return report, primary


def sides_from_counts(cells, pair, mult, bootstrap):
    """Return two standardized differences per phase, and optionally gap draws."""
    a, b = pair.split("-")
    x, y = cells[a], cells[b]
    same(x[..., :2], y[..., :2], "paired denominators")
    delta = x[..., 2:] - y[..., 2:]
    den = x[0, ..., :2]
    # Denominator counted once per image. Weights use all near negatives,
    # including empty cells, and do not vary with model, phase or draw.
    pop = den.sum(0)
    w = pop[0].sum(-1)/pop[0].sum()
    check(pop.min() > 0 and np.all(pop.sum(-1) == pop[0].sum(-1)), "strata population")
    side = np.einsum("stdi,d->sti", delta.sum(1)/pop, 100*w)
    if not bootstrap:
        return side, None
    sw, iw = mult
    cols = [0, 10]
    # Pool over resampled images before dividing. Keep each draw paired.
    nom = np.einsum("bs,bn,sntdi->btdi", sw, iw, delta[:, :, cols], optimize=True)
    denom = np.einsum("bn,ntdi->btdi", iw, den[:, cols], optimize=True)
    check(denom.min() > 0, "empty bootstrap stratum")
    cv = np.einsum("btdi,d,i->bt", nom/denom, 100*w, [1., -1.])
    gap = cv[:, 0]-cv[:, 1]
    return side, gap if a.endswith("0") else -gap


def rank_files(path, image_ids, seeds, arms, cells):
    """Verify the independently exported rank sums and matched-TP histograms."""
    folder = path.with_name(path.name+"_ranks")
    if not (folder/"effects.csv").is_file():
        return {}
    rows_ = {(r["dataset"], int(r["seed"]), int(r["origin"]), r["metric"]): r
             for r in rows(folder/"effects.csv")}
    check(len(rows_) == len(SETS)*len(seeds)*4, "rank table count")
    minima = {"T": 0, "R": 0}
    for ds in SETS:
        with np.load(folder/(ds+".npz"), allow_pickle=False) as z:
            check(z["ids"].tolist() == list(image_ids[ds]), "rank IDs")
            pop = z["pop"]
            check(pop.shape == (len(image_ids[ds]), 16, 3, 2), "rank population")
            w = pop[:, 0].sum((0, 2))/pop[:, 0].sum()
            same(w, z["freq"], "rank weights")
            check(np.all(pop.sum(-1) == pop[:, :1].sum(-1)), "rank populations by phase")
            hist = {}
            for arm in arms:
                current = np.stack([z[f"T{arm}_{s}"] for s in seeds])
                check(np.all((current >= 0) & (current <= pop)), "rank threshold counts")
                den = np.broadcast_to(pop, current.shape)
                hist[arm] = np.concatenate((den, current), axis=-1)
                if ds in cells:
                    same(hist[arm], cells[ds][arm], "count exports disagree")
            cells[ds] = hist
            for seed in seeds:
                for metric in minima:
                    for t, j in ((0, 0), (2, 10)):
                        lhs, rhs = (z[f"{metric}{arm}{t}_{seed}"] for arm in "JD")
                        for x in (lhs, rhs):
                            check(np.all((x >= 0) & (x <= pop+1.e-8)), "binned rank sum")
                            same(x.sum((-1, -2)), x[:, :1].sum((-1, -2)), "phase total")
                        rates = 100*(lhs.sum(0)-rhs.sum(0))/pop.sum(0)
                        c = (rates[:, :, 0]-rates[:, :, 1]) @ w
                        r = rows_[ds, seed, t, metric]
                        same(c, [float(r[f"C{i}"]) for i in range(16)], "rank phases")
                        same(c[j]-c[10-j], float(r["gap"]), "rank gap")
                        strict = int(c[j] < np.delete(c, j).min())
                        check(strict == int(r["strict"]), "rank minimum")
                        minima[metric] += strict
    return minima


def inspect(path, external=False, resize=False):
    saved = read(path/"summary.json")
    key = "source" if external else "dataset"
    entries = saved["sources" if external else "datasets"]
    seeds = [1240] if resize else [1240, 1241, 1242]
    check(saved["seeds"] == seeds and set(entries) == set(SETS), "protocol")
    arms = ("B", "J0", "D0", "J2", "D2") + (() if resize else ("P",))
    pairs = ("J0-D0", "J2-D2") + (("J0-P", "J2-P", "D0-P", "D2-P") if not external and not resize else ())
    k = len(seeds)
    # Group image counts by manifest ID so each source sees the same masonry rows.
    image_ids = {}
    for ds in SETS:
        idx = read(ROOT/"data"/(("Masonry" if external else ds)+".json"))
        ids = [i["id"] for i in idx["records"]] if external else idx["ids"][idx["n"]:]
        image_ids[ds] = {i: j for j, i in enumerate(ids)}
    counts = {ds: {a: np.full((k, len(image_ids[ds]), 4), -1, int) for a in arms} for ds in SETS}
    for r in rows(path/"images.csv"):
        ds = r[key]
        z = counts[ds][r["arm"]][seeds.index(int(r["seed"])), image_ids[ds][r["image"]]]
        check(z[0] == -1, "repeated image")
        z[:] = [int(r[x]) for x in ("tp", "fp", "fn", "tn")]
        tp, fp, fn, tn = z
        check(z.min() >= 0 and z.sum() == 224**2 and tp+fn > 0, "pixel counts")
        same(2*tp/(2*tp+fp+fn), float(r["F1"]), "per-image F1")
    run = {(r[key], r["arm"], int(r["seed"])): r for r in rows(path/"runs.csv")}
    diff = {(r[key], r["contrast"]): r for r in rows(path/"differences.csv")}
    check(len(run) == len(SETS)*len(arms)*k, "run count")
    cells = {}
    if (path/"strata.csv").is_file():
        cells = {ds: {a: np.full((k, len(image_ids[ds]), 16, 3, 4), -1, int)
                      for a in arms} for ds in SETS}
        for r in rows(path/"strata.csv"):
            ds = r[key]
            z = cells[ds][r["arm"]][seeds.index(int(r["seed"])), image_ids[ds][r["image"]],
                                    4*int(r["r"])+int(r["c"]), int(r["d"])-1]
            check(z[0] == -1, "duplicate stratum")
            z[:] = [int(r[x]) for x in ("bg_occ", "bg_empty", "fp_occ", "fp_empty")]
            check((z[:2] >= z[2:]).all(), "invalid FP count")
    rank = rank_files(path, image_ids, seeds, arms, cells)
    curves = {ds: {p: np.full((k, 16, 5), np.nan) for p in pairs} for ds in SETS}
    for r in rows(path/"phase.csv"):
        row = curves[r[key]][r["contrast"]][seeds.index(int(r["seed"])), 4*int(r["r"])+int(r["c"])]
        check(np.isnan(row[0]), "duplicate phase")
        row[:] = [float(r[x]) for x in ("occupied_pp", "empty_pp", "C_pp", "designated", "strict_min")]
    tab = {(r[key], r["contrast"], 4*int(r["r"])+int(r["c"])): r for r in rows(path/"phase_summary.csv")}
    records = {(r[key], int(r["seed"])): r for r in rows(path/("gaps.csv" if external else "primary.csv"))}
    out = dict(runs=len(run), images=sum(len(x) for x in image_ids.values())*k*len(arms),
               C_from="per-image strata" if cells else "recorded side differences")
    sources = []
    minimum = {p: 0 for p in pairs}
    opposing = 0
    for ds, ent in entries.items():
        f1, ap = {}, {}
        n = len(image_ids[ds])
        mult = sampled_counts(k, n)
        for arm, z in counts[ds].items():
            check(z.min() >= 0, "missing image")
            tp, fp, fn, _ = z.transpose(2, 0, 1)
            check(np.all(tp+fn == counts[ds]["B"][0, :, [0, 2]].sum(0)), "GT mismatch")
            f1[arm] = (2*tp/(2*tp+fp+fn))[None]
            ap[arm] = np.zeros((1, k))
            for j, seed in enumerate(seeds):
                rec = run[ds, arm, seed]
                receipt(rec, seed, arm, ds, external, resize)
                same(f1[arm][0, j].mean(), float(rec["F1"]), "run F1")
                ap[arm][0, j] = float(rec["AP"])
                target = counts[ds]["B"][j, :, 0].sum()
                check(target == int(rec["target_tp"]) and
                      int(rec["strict_tp"]) < target <= int(rec["tp_at_R"]), "recall target")
                same(100*(int(rec["tp_at_R"])-target)/(tp[j]+fn[j]).sum(),
                     float(rec["overshoot_pp"]), "overshoot")
            if cells:
                m = cells[ds][arm]
                check(m.min() >= 0 and np.all(m[..., :2] == m[:1, ..., :2]), "missing stratum or GT mismatch")
                totals = m[..., 2:].sum((-1, -2))
                check(np.all(totals == totals[:, :, :1]), "phase changes total FP")
        report, _ = scores(f1, ap, ent, mult, ds, diff)
        gaps, draws = [], []
        for pair, v in curves[ds].items():
            check(np.isfinite(v).all(), "incomplete phase grid")
            side = v[..., :2]
            if cells:
                side, draw = sides_from_counts(cells[ds], pair, mult, pair in pairs[:2])
                same(side, v[..., :2], pair+" rates")
                if draw is not None:
                    draws.append(draw)
            c = side[..., 0]-side[..., 1]
            same(c, v[..., 2], "contrast")
            t = 0 if pair[1] == "0" else 10
            check(np.all(v[..., 3] == (np.arange(16) == t)), "designated phase")
            strict = (c == c.min(1, keepdims=True))
            strict &= strict.sum(1, keepdims=True) == 1
            same(strict, v[..., 4], "strict minimum")
            minimum[pair] += int(strict[:, t].sum())
            check(int(strict[:, t].sum()) == ent["positions"][pair]["strict_min_seeds"], "minima")
            for pos in range(16):
                q = tab[ds, pair, pos]
                same([c[:, pos].mean(), strict[:, pos].sum()],
                     [float(q["mean_pp"]), int(q["strict_min_seeds"])], "phase summary")
            if pair in pairs[:2]:
                gaps.append(c[:, t]-c[:, 10-t])
                opposing += int(((side[:, t, 0] < 0) & (side[:, t, 1] > 0)).sum())
        gaps.append(np.mean(gaps, axis=0))
        if draws:
            draws.append(np.mean(draws, axis=0))
        for j, name in enumerate(GAP_KEYS):
            same(gaps[j], [float(records[ds, s][name]) for s in seeds], "per-seed gap")
            compare_stats(gaps[j], ent["secondary" if external else "primary"][name],
                          name, draws[j] if draws else None)
        report["G0_G2_H"] = np.mean(gaps, axis=1).round(6).tolist()
        report["J_D_min"] = int(sum(ent["positions"][p]["strict_min_seeds"] for p in pairs[:2]))
        out[ds] = report
        sources.append((f1, ap, gaps, draws))
    out["minima"] = {"J-D": sum(minimum[p] for p in pairs[:2]), "comparisons": 2*k*len(SETS)}
    if rank:
        check(rank["T"] == out["minima"]["J-D"], "matched TP minima")
        out["minima"]["rank_J-D"] = rank["R"]
    out["occ_down_empty_up"] = opposing
    if "P" in arms and not external:
        out["minima"].update({z+"-P": minimum[z+"0-P"]+minimum[z+"2-P"] for z in ("J", "D")})
    if external:
        all_f, all_ap = [{a: np.concatenate([x[i][a] for x in sources]) for a in arms} for i in (0, 1)]
        report, (per_pair, boot) = scores(all_f, all_ap, saved["overall"], mult, "equal_sources", diff)
        compare_stats(per_pair, saved["primary"], "external primary", boot)
        report["paired_median"] = round(float(np.median(per_pair)), 6)
        report["F1_interval"] = np.percentile(boot, [2.5, 97.5]).round(6).tolist()
        report["B_J0_percent"] = [round(100*float(all_f[a].mean()), 6) for a in ("B", "J0")]
        gg = np.concatenate([s[2] for s in sources], axis=1)
        for j, name in enumerate(GAP_KEYS):
            bb = np.mean([s[3][j] for s in sources], axis=0) if cells else None
            compare_stats(gg[j], saved["overall"]["secondary"][name], "external "+name, bb)
        report["G0_G2_H"] = gg.mean(1).round(6).tolist()
        if cells:
            report["H_interval"] = np.percentile(bb, [2.5, 97.5]).round(6).tolist()
        out["equal_sources"] = report
    else:
        passed = sum(bool((np.mean(g[:2], axis=1)<0).all()) for _, _, g, _ in sources)
        check(passed == saved["passed_datasets"] and (passed >= 2) == saved["direction_pass"], "direction")
        out["passed_datasets"] = passed
    return out


if __name__ == "__main__":
    result = dict(source_members=verify_manifest(ROOT),
                  validation=inspect(ROOT/"results_r1"),
                  masonry=inspect(ROOT/"external_results", external=True),
                  units="percentage points except B_J0_percent; AP checked from run summaries only")
    other = ROOT/"resize"
    if (other/"results"/"summary.json").is_file():
        if (other/"sha.json").exists():
            result["resize_members"] = verify_manifest(other)
        result["resize"] = inspect(other/"results", resize=True)
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))

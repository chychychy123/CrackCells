"""Score paired J-D validation predictions with NumPy on the CPU.

    python phases.py ROOT
    python phases.py ROOT --check-only   # replay original saved 4x4 aggregates

phase_long.csv has one row per scoring offset per trained J-D pair. phase.csv
compares two such matrices, one trained at (0,0) and one at a specified offset.
G0, G2 and H are in percentage points. The subscript 2 always means the
second origin, including asymmetric offsets. R is the within-image positive
midrank of each background pixel. T is a binary FP at pooled Base recall.
Exclude defined=0 rows from inference (zero Base recall, all-empty T masks).

phase_random.csv and phase_random_long.csv compare J0, D0, and Rnd to the
same P predictions at all 16 offsets. "Aligned" is the fixed (0,0) reference
for all three arms, not a selected training origin for Rnd. F1 and AP are
fractions. Contrasts, ranges and score differences are percentage points.
"""
import argparse
import csv
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

SEED = 1240
SPLITS = {"DeepCrack": (240, 60), "CrackForest": (75, 19), "CrackTree260": (168, 42)}
# Suffixes identify the J and D files. Coordinates are cell starts, not padding.
DESIGN = {
    2: {"res": {"20": (0, 0), "21": (1, 1)}},
    3: {"res": {"30": (0, 0), "31": (1, 1)}},
    4: {"res": {"0": (0, 0), "2": (2, 2), "13": (1, 3), "10": (1, 0), "11": (1, 1)},
        "plain": {"0": (0, 0), "2": (2, 2)},
        "mit": {"0": (0, 0), "2": (2, 2)}},
    5: {"res": {"50": (0, 0), "52": (2, 2)}},
    8: {"res": {"80": (0, 0), "84": (4, 4)}},
}
KEY = "arch dataset seed size metric defined reason".split()
SHORT = KEY + "origin0 origin2 contrast0 contrast2 G0 G2 H min0 min2 min0_pp min2_pp strict0 strict2".split()
LONG = KEY + ("origin contrast r c occupied_pp empty_pp C_pp designated is_min strict_min "
              "base_tp positives J_threshold J_tp D_threshold D_tp").split()
RANDOM = KEY + ("arm contrast aligned_pp mean_other_pp aligned_minus_other_pp C00_minus_C22_pp "
                "peak_to_peak_pp min_pp max_pp minima strict00 F1 AP P_F1 P_AP dF1_pp dAP_pp "
                "base_tp positives arm_threshold arm_tp P_threshold P_tp").split()
RANDOM_LONG = KEY + "arm contrast r c occupied_pp empty_pp C_pp is_min strict_min".split()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def validation(path, ds):
    n, nv = SPLITS[ds]
    with np.load(path, allow_pickle=False) as z:
        require(int(z["n"]) == n, f"training size: {path}")
        y, ids = z["y"], z["ids"].tolist()
    require(y.shape == (n + nv, 224, 224) and y.dtype == np.bool_, path)
    require(len(set(ids)) == len(ids) == len(y), f"IDs: {path}")
    require(y[n:].any((1, 2)).all(), f"empty validation mask: {path}")
    return y[n:].copy(), ids[n:]


def run_path(root, ds, arch, arm):
    name = f"{ds}_{arm}_{SEED}"
    if arch == "res" and arm in {"B", "P", "J0", "D0", "J2", "D2"}:
        return root / "runs" / name / "pred.npz"
    return root / "cvstudy" / "runs" / f"{arch}_{name}" / "pred.npz"


def load_run(path, y, ids):
    with np.load(path, allow_pickle=False) as z:
        require(z["ids"].tolist() == ids, f"ID order: {path}")
        p, counts = z["prob"], z["counts"]
    require(p.dtype == np.float32 and p.shape == y.shape and 0 <= p.min() <= p.max() <= 1, path)
    pred = p > .5
    expected = np.stack([m.sum((1, 2)) for m in
                         (pred & y, pred & ~y, ~pred & y, ~pred & ~y)], axis=1)
    require(np.array_equal(counts, expected), f"threshold counts: {path}")
    return p, int(expected[:, 0].sum())


def occupancy(y, size, r, c):
    n, h, w = y.shape
    top, left = (-r) % size, (-c) % size
    z = np.pad(y, ((0, 0), (top, (-h-top) % size), (left, (-w-left) % size)))
    cells = z.reshape(n, z.shape[1]//size, size, z.shape[2]//size, size).any((2, 4))
    return cells.repeat(size, 1).repeat(size, 2)[:, top:top+h, left:left+w]


def histogram(labels, n, size, values=None):
    """Preserve original order of accumulation by image for exact replay."""
    width = (size - 1) * 2
    bins = np.stack([np.bincount(k, weights=values, minlength=n*width).reshape(n, size-1, 2)
                     for k in labels], axis=1)
    totals = bins.sum(-1)
    require(np.allclose(totals, totals[:, :1], rtol=1e-12, atol=1e-9), "phase marginal mismatch")
    return bins


class PhaseLabels:
    """Keep one bit per near pixel per offset. Decode one offset at a time."""

    def __init__(self, code):
        self.code = code
        self.empty = []

    def __iter__(self):
        for bits in self.empty:
            yield self.code + np.unpackbits(bits, count=len(self.code))


def groups(y, size):
    """Pooled weights over all background distances 1 through size-1."""
    reached = y
    d = np.zeros(y.shape, np.uint8)
    for k in range(1, size):
        v = reached.copy()
        v[:, 1:] |= reached[:, :-1]
        v[:, :-1] |= reached[:, 1:]
        b = v.copy()
        b[:, :, 1:] |= v[:, :, :-1]
        b[:, :, :-1] |= v[:, :, 1:]
        d[b & ~reached] = k
        reached = b
    near = np.flatnonzero(d)
    image = near // (y.shape[1]*y.shape[2])
    dist = d.ravel()[near]
    code = 2 * ((size - 1)*image + dist - 1)
    labels = PhaseLabels(code)
    for r, c in np.ndindex(size, size):
        occ = occupancy(y, size, r, c)
        require(occ[y].all() and not (occ & ~reached).any(), "occupancy outside distance band")
        labels.empty.append(np.packbits(~occ.ravel()[near]))
    pop = histogram(labels, len(y), size).sum(0)
    require(pop.min() > 0, "empty pooled occupancy or distance group")
    weights = np.bincount(dist, minlength=size)[1:] / len(near)
    return near, labels, pop, weights


def midranks(p, y, near):
    """P(positive score < background score) plus half the tied fraction."""
    rr = np.empty(len(near), np.float64)
    bounds = np.searchsorted(near, np.arange(len(p)+1) * p[0].size)
    s = p.ravel()[near]
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        pos = np.sort(p[i, y[i]])
        ss = s[lo:hi]
        rr[lo:hi] = (pos.searchsorted(ss, "left") + pos.searchsorted(ss, "right"))/(2*len(pos))
    return rr


def matched(p, y, near, target):
    if target == 0:
        return np.zeros(len(near), dtype=bool), None, 0
    positives = p[y]
    require(0 < target <= len(positives), "invalid Base TP count")
    # The target-th largest pooled positive score, including every tie.
    cutoff = np.partition(positives, -target)[-target]
    actual = int((positives >= cutoff).sum())
    require((positives > cutoff).sum() < target <= actual, "threshold tie mismatch")
    return p.ravel()[near] >= cutoff, float(cutoff), actual


def arm_bins(p, y, size, near, labels, target):
    bins = {"R": histogram(labels, len(y), size, midranks(p, y, near)).sum(0)}
    cutoff = actual = None
    if target is not None:
        hit, cutoff, actual = matched(p, y, near, target)
        bins["T"] = histogram((k[hit] for k in labels), len(y), size).sum(0)
    return bins, cutoff, actual


def contrast(j, d, pop, weights):
    rate = (j - d) / pop
    side = (rate * weights[:, None]).sum(-2) * 100
    return side[:, 0] - side[:, 1], side


def coord(rc):
    return f"{rc[0]},{rc[1]}"


def minima(v, size):
    return "|".join(coord(divmod(int(i), size)) for i in np.flatnonzero(v == v.min()))


def summary(v0, v2, size, other):
    j = other[0]*size + other[1]
    g0, g2 = v0[0] - v0[j], v2[j] - v2[0]
    return dict(G0=g0, G2=g2, H=(g0+g2)/2, min0=minima(v0, size), min2=minima(v2, size),
                min0_pp=v0.min(), min2_pp=v2.min(),
                strict0=int(v0[0] < v0[1:].min()), strict2=int(v2[j] < np.delete(v2, j).min()))


def validation_scores(p, y):
    """Macro F1 at >0.5, pooled AP with ties and no interpolation."""
    mask = p > .5
    tp = (mask & y).sum((1, 2))
    f1 = (2*tp/(mask.sum((1, 2)) + y.sum((1, 2)))).mean()
    levels, count = np.unique(p[y], return_counts=True)
    at_least = np.cumsum(count[::-1])[::-1]
    offered = p.size - np.searchsorted(np.sort(p.ravel()), levels, side="left")
    ap = np.dot(count.astype(float), at_least / offered) / at_least[0]
    return f1, ap


def random_study(root, ds, y, ids, grouping, target, ref, rows, offsets):
    """All 4x4 contrasts share the original Presence model, even for Rnd."""
    near, labels, pop, weights = grouping

    def measure(path):
        p, _ = load_run(path, y, ids)
        stats = arm_bins(p, y, 4, near, labels, target)
        return stats, validation_scores(p, y)

    presence = run_path(root, ds, "res", "P")
    if not presence.is_file():
        print("Pending:", presence.parent.name)
        return
    baseline, (pf1, pap) = measure(presence)
    for arm in ("J0", "D0", "Rnd"):
        path = run_path(root, ds, "res", arm)
        if not path.is_file():
            print("Pending:", path.parent.name)
            continue
        current, (f1, ap) = measure(path)
        for metric in current[0]:
            v, side = contrast(current[0][metric], baseline[0][metric], pop, weights)
            name = f"{arm}-P"
            key = (ds, metric, name)
            if key in ref:
                check(v, key, ref)
            valid = metric == "R" or target > 0
            info = dict(arch="res", dataset=ds, seed=SEED, size=4, metric=metric,
                        defined=int(valid), reason="" if valid else "base_zero_recall",
                        arm=arm, contrast=name)
            details = dict(F1=f1, AP=ap, P_F1=pf1, P_AP=pap,
                           dF1_pp=100*(f1-pf1), dAP_pp=100*(ap-pap),
                           base_tp=target, positives=int(y.sum()))
            if metric == "T":
                details.update(arm_threshold=current[1], arm_tp=current[2],
                               P_threshold=baseline[1], P_tp=baseline[2])
            is_min = v == v.min()
            strict = is_min & (is_min.sum() == 1)
            rows.append(dict(**info, **details, aligned_pp=v[0], mean_other_pp=v[1:].mean(),
                             aligned_minus_other_pp=v[0]-v[1:].mean(), C00_minus_C22_pp=v[0]-v[10],
                             peak_to_peak_pp=np.ptp(v), min_pp=v.min(), max_pp=v.max(),
                             minima=minima(v, 4), strict00=int(strict[0])))
            for i, (r, c) in enumerate(np.ndindex(4, 4)):
                offsets.append(dict(**info, r=r, c=c, occupied_pp=side[i, 0],
                                    empty_pp=side[i, 1], C_pp=v[i],
                                    is_min=int(is_min[i]), strict_min=int(strict[i])))


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if int(row["seed"]) == SEED]


def reference(root):
    """Original per-seed C matrices, not averages across training seeds."""
    ref = {}
    for row in read_rows(root/"results_r1_ranks"/"effects.csv"):
        key = (row["dataset"], row["metric"], row["origin"])
        ref[key] = np.array([float(row[f"C{i}"]) for i in range(16)])
    for row in read_rows(root/"results_r1"/"phase.csv"):
        name = row["contrast"]
        if name not in ("J0-D0", "J2-D2", "J0-P", "D0-P"):
            continue
        key = (row["dataset"], "T", name if name.endswith("-P") else name[1])
        v = ref.setdefault(key, np.full(16, np.nan))
        i = int(row["r"])*4 + int(row["c"])
        x = float(row["C_pp"])
        require(np.isnan(v[i]) or abs(x-v[i]) < 1e-10, f"old summaries disagree: {key}")
        v[i] = x
    return ref


def check(v, key, ref):
    np.testing.assert_allclose(v, ref[key], rtol=0, atol=1e-10, err_msg=str(key))


def replay(root, ref):
    """Verify the score, minima and gaps using the original image-level bins."""
    previous = {x["dataset"]: x for x in read_rows(root/"results_r1"/"primary.csv")}
    for ds in SPLITS:
        with np.load(root/"results_r1_ranks"/f"{ds}.npz", allow_pickle=False) as z:
            for metric in ("R", "T"):
                vec = []
                for suffix in ("0", "2"):
                    j, d = [z[f"{metric}{arm}{suffix}_{SEED}"].sum(0) for arm in "JD"]
                    v, _ = contrast(j, d, z["pop"].sum(0), z["freq"])
                    check(v, (ds, metric, suffix), ref)
                    vec.append(v)
                row = summary(*vec, 4, (2, 2))
                if metric == "T":
                    for arm in ("J0", "D0"):
                        j, d = [z[f"T{a}_{SEED}"].sum(0) for a in (arm, "P")]
                        v, _ = contrast(j, d, z["pop"].sum(0), z["freq"])
                        check(v, (ds, "T", arm + "-P"), ref)
                    expected = [float(previous[ds][k]) for k in ("gap0_pp", "gap2_pp", "effect_pp")]
                    np.testing.assert_allclose([row[k] for k in ("G0", "G2", "H")], expected,
                                               rtol=0, atol=1e-10)
                print(ds, metric, row)


def study(root, ds, ref, short, long, random_rows, random_offsets):
    path = root / "data" / f"{ds}.npz"
    if not path.is_file():
        print(f"Skipping {ds}: missing {path}")
        return
    y, ids = validation(path, ds)
    anchors = {}
    for size, models in DESIGN.items():
        grouping = None
        for arch, origins in models.items():
            paths = {s: [run_path(root, ds, arch, a+s) for a in "JD"] for s in origins}
            ready = [s for s in origins if all(p.is_file() for p in paths[s])]
            missing = [p.parent.name for pair in paths.values() for p in pair if not p.is_file()]
            if missing:
                print("Pending:", *missing)
            presence_comparison = arch == "res" and size == 4 and run_path(root, ds, arch, "P").is_file()
            if not (ready or presence_comparison):
                continue
            if grouping is None:
                grouping = groups(y, size)
            near, labels, pop, weights = grouping
            if arch not in anchors:
                base = run_path(root, ds, arch, "B")
                anchors[arch] = load_run(base, y, ids)[1] if base.is_file() else None
                if anchors[arch] is None:
                    print(f"Pending Base, scoring R only: {base}")
            target = anchors[arch]
            if size == 4 and arch == "res":
                random_study(root, ds, y, ids, grouping, target, ref, random_rows, random_offsets)
            by_metric = {"R": {}, "T": {}}
            for suffix in ready:
                origin = origins[suffix]
                j, d = [arm_bins(load_run(p, y, ids)[0], y, size, near, labels, target)
                        for p in paths[suffix]]
                for metric in j[0]:
                    v, side = contrast(j[0][metric], d[0][metric], pop, weights)
                    key = (ds, metric, suffix)
                    if arch == "res" and size == 4 and key in ref:
                        check(v, key, ref)
                        print("Verified old 4x4:", *key)
                    by_metric[metric][suffix] = v
                    valid = metric == "R" or target > 0
                    info = dict(arch=arch, dataset=ds, seed=SEED, size=size, metric=metric,
                                defined=int(valid), reason="" if valid else "base_zero_recall")
                    is_min = v == v.min()
                    detail = dict(origin=coord(origin), contrast=f"J{suffix}-D{suffix}",
                                  base_tp=target, positives=int(y.sum()))
                    if metric == "T":
                        detail.update(J_threshold=j[1], J_tp=j[2], D_threshold=d[1], D_tp=d[2])
                    for i, (r, c) in enumerate(np.ndindex(size, size)):
                        long.append(dict(**info, **detail, r=r, c=c, occupied_pp=side[i, 0],
                                         empty_pp=side[i, 1], C_pp=v[i], designated=int((r, c) == origin),
                                         is_min=int(is_min[i]), strict_min=int(is_min[i] and is_min.sum() == 1)))
                    first = next(iter(origins))
                    if suffix != first and first in by_metric[metric]:
                        result = summary(by_metric[metric][first], v, size, origin)
                        short.append(dict(**info, origin0=coord(origins[first]), origin2=coord(origin),
                                          contrast0=f"J{first}-D{first}", contrast2=detail["contrast"], **result))


def write_table(path, fields, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-only", action="store_true", help="verify archived 4x4 aggregates and exit")
    args = parser.parse_args()
    root = args.root
    require(root.is_dir(), f"missing root directory: {root}")
    ref = reference(root)
    if args.check_only:
        replay(root, ref)
        return
    if not ref:
        print("Original 4x4 CSVs unavailable, skipping comparison against archived scores.")
    short, long, random_rows, random_offsets = [], [], [], []
    for ds in SPLITS:
        study(root, ds, ref, short, long, random_rows, random_offsets)
    out = root / "cvstudy" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    write_table(out/"phase.csv", SHORT, short)
    write_table(out/"phase_long.csv", LONG, long)
    write_table(out/"phase_random.csv", RANDOM, random_rows)
    write_table(out/"phase_random_long.csv", RANDOM_LONG, random_offsets)
    print(f"J-D: {len(short)} comparisons and {len(long)} offsets. "
          f"Versus P: {len(random_rows)} comparisons and {len(random_offsets)} offsets. Output: {out}")


if __name__ == "__main__":
    main()

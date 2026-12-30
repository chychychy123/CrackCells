"""Post hoc equal-image, equal-distance sensitivity analysis for the 4x4 runs.

python addenda/within_image.py [--root CrackCells/halfcell]

Use the frozen validation sufficient statistics, no model evaluation. T denotes
matched-recall false positives at the original thresholds, R within-image ranks.
All gaps and intervals are in percentage points. Column G2 is Gb for b=(2,2).
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = {"DeepCrack": 60, "CrackForest": 19, "CrackTree260": 42}
SEEDS, REPS, RNG = (1240, 1241, 1242), 10_000, 20261220
ORIGINS = (0, 2)
POSITIONS = (0, 10)  # row-major indices of (0,0), (2,2) in the 4x4 grid


def checked(root, hashes, name):
    key = "results_r1_ranks/" + name
    path = root / key
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
        raise ValueError(f"Archive checksum mismatch for {path}")
    return path


def weights(n):
    # Same crossed draws as analyze_r1.py, reinitialized per dataset.
    rng = np.random.default_rng(RNG)
    k = len(SEEDS)
    seed = rng.multinomial(k, np.full(k, 1/k), size=REPS)
    image = rng.multinomial(n, np.full(n, 1/n), size=REPS)
    return (seed[:, :, None]*image[:, None, :]).reshape(REPS, k*n)/(k*n)


def measure(z, ds, metric, ref, draws):
    pop = z["pop"]
    n = SETS[ds]
    if pop.shape != (n, 16, 3, 2) or len(set(z["ids"].tolist())) != n:
        raise ValueError(f"Unexpected validation support for {ds}")
    # The common sample must exist for both sides at every scoring origin.
    valid = (pop > 0).all(axis=(1, 3))
    if not valid.all():
        raise ValueError(f"{ds} lacks full support; do not silently change denominators")
    if not np.all(pop.sum(-1) == pop[:, :1].sum(-1)):
        raise ValueError("Distance populations change with the offset")
    c = np.empty((2, len(SEEDS), n, 16))
    for t, origin in enumerate(ORIGINS):
        for s, seed in enumerate(SEEDS):
            j, d = (z[f"{metric}{arm}{origin}_{seed}"] for arm in "JD")
            delta = j-d
            # Check all archived pooled contrasts before changing their weights.
            pooled = delta.sum(0)/pop.sum(0)
            old = 100*((pooled[..., 0]-pooled[..., 1]) @ z["freq"])
            np.testing.assert_allclose(old, ref[ds, metric, seed, origin], atol=1e-10, rtol=0)
            # First contrast the two groups inside the same image and distance.
            rate = delta/pop
            c[t, s] = 100*(rate[..., 0]-rate[..., 1]).mean(axis=-1)
    per_seed = c.mean(axis=2)
    hit = np.stack([per_seed[t, :, i] < np.delete(per_seed[t], i, axis=-1).min(axis=-1)
                    for t, i in enumerate(POSITIONS)])
    g0 = c[0, :, :, 0]-c[0, :, :, 10]
    g2 = c[1, :, :, 10]-c[1, :, :, 0]
    stats = np.stack([g0, g2, (g0+g2)/2], axis=-1)
    boot = draws @ stats.reshape(-1, 3)
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    row = dict(dataset=ds, metric=metric, images=n, image_distances=int(valid.sum()),
               min_group_size=int(pop.min()), strict0=int(hit[0].sum()),
               strict2=int(hit[1].sum()), strict_total=int(hit.sum()),
               trials=int(hit.size), seeds_both_negative=int((stats.mean(1)[:, :2] < 0).all(1).sum()))
    for i, label in enumerate(("G0", "G2", "H")):
        row[label] = stats[:, :, i].mean()
        row[label+"_lo"], row[label+"_hi"] = low[i], high[i]
        for s, seed in enumerate(SEEDS):
            row[f"{label}_{seed}"] = stats[s, :, i].mean()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent/"CrackCells"/"halfcell")
    parser.add_argument("--out", type=Path, default=HERE/"within_image.csv")
    args = parser.parse_args()
    hashes = json.loads((args.root/"rank_sha.json").read_text(encoding="utf-8-sig"))
    with checked(args.root, hashes, "effects.csv").open(encoding="utf-8-sig", newline="") as f:
        ref = {(r["dataset"], r["metric"], int(r["seed"]), int(r["origin"])):
               [float(r[f"C{i}"]) for i in range(16)] for r in csv.DictReader(f)}
    rows = []
    for ds, n in SETS.items():
        draws = weights(n)
        with np.load(checked(args.root, hashes, ds+".npz"), allow_pickle=False) as z:
            for metric in ("T", "R"):
                r = measure(z, ds, metric, ref, draws)
                rows.append(r)
                print(f"{ds} {metric} {r['G0']:.2f} {r['G2']:.2f} "
                      f"{r['H']:.2f} [{r['H_lo']:.2f}, {r['H_hi']:.2f}] "
                      f"{r['strict_total']}/{r['trials']}")
    with args.out.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()

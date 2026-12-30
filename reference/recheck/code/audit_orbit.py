"""CPU-only audit. Run python -B code/audit_orbit.py . [--partial] [--fresh].

In addition to replaying the training records, verify all training labels,
the 16 normalized phases, projection, saved budgets and D4 covariance.
Uses audit_fits.py for the common residual checkpoint and validation checks.
"""
import argparse
import csv
import json
from pathlib import Path

import audit_fits as af
from audit_fits import check, read, sha
import numpy as np
import torch
from orbit_weights import make


def construct(y):
    """Independent reference using clipped intervals and summed-area rings."""
    n, h, w = y.shape
    p = np.arange(h)
    parts = []
    for origin in range(4):
        cells = (p-origin)//4
        starts = np.flatnonzero(np.r_[True, np.diff(cells) != 0])
        parts.append((starts, cells-cells[0]))
    a = np.zeros(y.shape, dtype=np.float64)
    area = np.zeros((n, 16), dtype=np.int64)
    for r, (rr, ri) in enumerate(parts):
        rows = np.logical_or.reduceat(y, rr, axis=1)
        for c, (cc, ci) in enumerate(parts):
            occupied = np.logical_or.reduceat(rows, cc, axis=2)[:, ri[:, None], ci]
            m = area[:, 4*r+c] = occupied.sum((1, 2))
            check(np.all(occupied[y]), "foreground missing from occupied cells")
            a += occupied*(1.0/(16*np.maximum(1, m)))[:, None, None]
    integral = np.pad(y.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    covered = y.copy()
    o = np.where(y, a, 0)
    for d in range(1, 4):
        left, right = np.maximum(p-d, 0), np.minimum(p+d+1, h)
        def corner(i, j):
            return integral[:, i[:, None], j]
        next_cover = corner(left, left)+corner(right, right) > corner(left, right)+corner(right, left)
        ring = next_cover & ~covered
        mass = (ring*a).sum((1, 2))
        mean = mass/np.maximum(ring.sum((1, 2)), 1)
        o[ring] = np.broadcast_to(mean[:, None, None], y.shape)[ring]
        check(np.allclose((ring*o).sum((1, 2)), mass, rtol=0, atol=1e-12), "shell mass")
        covered = next_cover
    check(not a[~covered].any() and np.array_equal(o[y], a[y]), "support or positive coefficient")
    for x in (a, o):
        check(np.allclose(x.sum((1, 2)), y.any((1, 2)), rtol=0, atol=1e-12), "normalization")
    total = np.divide(1., area, out=np.zeros_like(area, dtype=float), where=area > 0).mean(1)
    variance = total-(a*a).sum((1, 2))
    projection = ((a-o)**2).sum((1, 2))
    residual = (o*o).sum((1, 2))
    check(np.allclose(total, variance+projection+residual, rtol=0, atol=1e-13), "energy decomposition")
    return a, o, area, np.column_stack((total, variance, projection, residual))


def check_block(y, budget, energy):
    a, o, area, stats = construct(y)
    check(np.array_equal(area, budget), "saved phase mass mismatch")
    check(np.allclose(stats, energy, atol=1e-13, rtol=0), "saved energy mismatch")
    worst = 0.
    for flip in (0, 1):
        for rot in range(4):
            def transform(image):
                return np.rot90(image[:, ::-1] if flip else image, rot, axes=(1, 2))
            # Transform cell boundaries on a square of side divisible by four.
            r, c = np.indices((4, 4)).reshape(2, -1)
            if flip:
                r = -r
            for _ in range(rot):
                r, c = -c, r
            perm = (r % 4)*4 + (c % 4)
            aa, oo, mass, values = make(transform(y))
            check(np.array_equal(mass[:, perm], area), "D4 phase permutation", flip, rot)
            check(np.allclose(values, stats, rtol=0, atol=1e-13), "D4 energy", flip, rot)
            worst = max(worst, float(np.max(np.abs(aa-transform(a)))),
                        float(np.max(np.abs(oo-transform(o)))))
            check(worst <= 1e-13, "D4 coefficient discrepancy", flip, rot, worst)
    return worst


def budgets(root, ds, path):
    n = af.SPLITS[ds][0]
    with np.load(root.parent/"data"/(ds+".npz"), allow_pickle=False) as f:
        ids, y = f["ids"][:n], f["y"][:n]
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(ids, z["ids"]), ds, "budget IDs")
        mass, energy = z["mass"], z["energy"]
    check(mass.shape == (n, 16) and energy.shape == (n, 4), ds, "budget shape")
    errors = []
    for start in range(0, n, 16):
        i = slice(start, start+16)
        errors.append(check_block(y[i], mass[i], energy[i]))
    print("verified", ds, "training masks", n, "all 8 transforms", max(errors), flush=True)
    return dict(sha=sha(path), images=n, transforms=8*n, max_error=max(errors))


def audit(root, partial, fresh):
    torch.set_num_threads(2)
    jobs = [("orbit", ds, s, a) for ds in af.SPLITS for s in range(1240, 1243) for a in "AO"]
    plan = root/"orbit_plan.json"
    check(list(map(tuple, read(plan))) == jobs, "orbit plan")
    names = {af.run_name(job) for job in jobs}
    check({d.name for d in (root/"runs").glob("orbit_*") if d.is_dir()} <= names, "unplanned orbit fit")
    env = root/"environment3.json"
    source = {k: sha(root/"code"/k) for k in ("model.py", "orbit.py", "orbit_weights.py")}
    check(all(read(env)["source"][k] == v for k, v in source.items()), "training source changed")
    status = root/"logs"/"orbit.exitcode"
    exitcode = int(status.read_text().strip()) if status.exists() else None
    check(partial or exitcode in (None, 0), "orbit exit status", exitcode)
    inputs = {ds: af.data(root, ds) for ds in af.SPLITS}
    context = dict(root=str(root), audit_sha=sha(Path(__file__)), common_sha=sha(Path(af.__file__)),
                   plan_sha=sha(plan), env_sha=sha(env), sources=source,
                   torch=str(torch.__version__), numpy=np.__version__,
                   data={ds: val[2] for ds, val in inputs.items()})
    output = root/"audit_orbit.json"
    prior = read(output) if output.exists() and not fresh else {}
    if prior.get("context") != context:
        prior = {}
    weights = {}
    for ds in af.SPLITS:
        path = root/"tables"/f"orbit_budget_{ds}.npz"
        if partial and not any((root/"runs"/af.run_name(j)/"complete.json").exists()
                               for j in jobs if j[1] == ds):
            continue
        previous = prior.get("budgets", {}).get(ds, {})
        weights[ds] = previous if previous.get("sha") == sha(path) else budgets(root, ds, path)
    records, rows, pending, blocks, anchors = {}, [], [], {}, {}
    reused = 0
    for job in jobs:
        arch, ds, seed, arm = job
        name = af.run_name(job)
        path = root/"runs"/name
        if not (path/"complete.json").is_file() or ds not in weights:
            pending.append(name)
            continue
        # Both new arms use the residual network with the presence head.
        row, detail, hit = af.verify_one(path, ("res", ds, seed, arm), 3, inputs[ds],
                                         prior.get("records", {}).get(name, {}))
        row["arch"] = arch
        for original in ("J0", "D0"):
            key = f"{ds}_{original}_{seed}"
            p = root.parent/"runs"/key/"complete.json"
            old = read(p)
            check((old["run"], old["steps"], old["order"], old["common"], old["params"]) ==
                  (key, 720, row["order"], row["common"], row["params"]), key, "archived pairing")
            anchors[key] = sha(p)
        paired = (row["initial_tensors"], row["order"], row["gpu_rng"])
        check(blocks.setdefault((ds, seed), paired) == paired, name, "A/O pairing")
        rows.append(row)
        records[name] = detail
        reused += int(hit)
    check(partial or not pending, "missing orbit runs", pending)
    table = root/"tables"/"orbit_fits.csv"
    temp = table.with_suffix(".writing")
    with temp.open("w", encoding="utf-8", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temp.replace(table)
    result = dict(passed=not partial and not pending, partial=partial, planned=len(jobs),
                  runs=len(rows), pending=pending, cached=reused, paired_blocks=len(blocks),
                  steps=sum(row["steps"] for row in rows), validation_points=24*len(rows),
                  validation_predictions=sum(row["images"] for row in rows),
                  max_validation_F1_difference=max((r["validation_error"] for r in records.values()), default=None),
                  fits_sha=sha(table), exitcode=exitcode, context=context, archived_anchors=anchors,
                  budgets=weights, records=records)
    temp = output.with_suffix(".writing")
    temp.write_text(json.dumps(result, indent=1, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(output)
    print("PARTIAL" if partial else "PASS", len(rows), "fits", len(pending), "pending",
          reused, "cached", "max F1 error", result["max_validation_F1_difference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    audit(args.root.resolve(), args.partial, args.fresh)

"""CPU audit for queue_grid.py. Run from cvstudy with the training environment.

    python -B code/audit_fits.py . --partial
    python -B code/audit_fits.py .             # require all 114 completed fits
    python -B code/audit_fits.py . --fresh     # bypass the previous local cache

Outputs tables/fits.csv and audit_fits.json. A partial run is never a final pass.
The local cache trusts file identity, size, ctime and nanosecond mtime. Only
unchanged, previously verified artifacts are eligible for reuse. Validation
and sampling replay always run. No inference, accelerator or test data needed.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import struct
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch
from backbones import build
from model import Net


SPLITS = {"CrackForest": (75, 19), "CrackTree260": (168, 42), "DeepCrack": (240, 60)}
CORE = ("B", "J0", "D0")
FILES = {"initial.pt", "last.pt", "history.jsonl", "pred.npz", "order.npz"}


def check(ok, *context):
    if not ok:
        raise ValueError(" ".join(map(str, context)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def scheduled():
    jobs = []
    for ds in SPLITS:
        for arch in ("mit", "plain"):
            jobs.extend((arch, ds, 1240, a) for a in CORE + ("J2", "D2"))
        jobs.extend(("res", ds, 1240, a+code)
                    for code in ("30", "31", "50", "52", "13") for a in "JD")
        jobs.append(("res", ds, 1240, "Rnd"))
    for ds in SPLITS:
        for s in range(1240, 1243 if ds == "CrackTree260" else 1241):
            jobs.extend(("long", ds, s, a) for a in CORE)
    for ds in SPLITS:
        jobs.extend(("res", ds, 1240, a+code)
                    for code in ("20", "21", "80", "84", "10", "11") for a in "JD")
    check(len(set(jobs)) == len(jobs) == 114, "design")
    return jobs


def run_name(job):
    arch, ds, seed, arm = job
    return f"{arch}_{ds}_{arm}_{seed}"


def data(root, ds):
    n, nv = SPLITS[ds]
    path = root.parent / "data" / (ds+".npz")
    meta = read(path.with_suffix(".json"))
    check(sha(path) == meta["sha"], ds, "data SHA")
    with np.load(path, allow_pickle=False) as f:
        ids, x, y = f["ids"].tolist(), f["x"], f["y"]
        check(int(f["n"]) == meta["n"] == n, ds, "split")
    check(x.shape == y.shape == (n+nv, 224, 224), ds, "shape")
    check(x.dtype == np.uint8 and y.dtype == np.bool_, ds, "types")
    check(ids == meta["ids"] and len(set(ids)) == len(ids) == n+nv, ds, "IDs")
    for key, a in (("x", x), ("y", y)):
        check([digest(row) for row in a] == meta[key], ds, key, "image hashes")
    check(not set(meta["x"][:n]) & set(meta["x"][n:]), ds, "train/validation overlap")
    return ids[n:], y[n:].copy(), meta["sha"]


@lru_cache(None)
def schedule(n, seed, steps):
    rng = np.random.default_rng(seed)
    draw = np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*16/n))])
    order = draw[:steps*16].reshape(steps, 16)
    d4 = rng.integers(8, size=order.shape)
    pair = hashlib.sha256(order.tobytes()+d4.tobytes()).hexdigest()
    return order, d4, pair, rng.bit_generator.state


def sampling(path, n, seed, steps, arm):
    order, d4, pair, rng_state = schedule(n, seed, steps)
    with np.load(path/"order.npz", allow_pickle=False) as f:
        for key, expected in (("order", order), ("dihedral", d4)):
            a = f[key]
            check(a.dtype == expected.dtype and np.array_equal(a, expected), path, key)
    if steps > 720:
        check(np.array_equal(order[:720], schedule(n, seed, 720)[0]), path, "sample prefix")
    if arm == "Rnd":
        actual = np.load(path/"phases.npy", allow_pickle=False)
        expected = np.random.default_rng(200000+seed).integers(0, 4, (steps, 16, 2))
        check(np.array_equal(actual, expected), path, "phase replay")
    return pair, rng_state


def history(path, steps):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(len(rows)*30 == steps, path, "validation count")
    prev = 0
    for j, row in enumerate(rows, 1):
        k, v = j*30, row["all_losses"]
        lr = 1e-5 + .5*(.001-1e-5)*(1+math.cos(math.pi*(k-1)/(steps-1)))
        check(row["step"] == k and len(v) == 30 and all(map(math.isfinite, v)), path, k)
        check(abs(math.fsum(v)/30-row["train_loss"]) < 1e-10, path, k, "loss")
        check(abs(lr-row["lr"]) < 1e-14 and 0 <= row["val"] <= 1, path, k, "lr/val")
        check(prev <= row["elapsed"] < 3600, path, k, "elapsed")
        prev = row["elapsed"]
    return rows[-1]["val"], prev


def prediction(path, ids, y):
    with np.load(path, allow_pickle=False) as f:
        p, recorded = f["prob"], f["counts"]
        check(f["ids"].tolist() == ids, path, "validation IDs")
    check(p.shape == y.shape and p.dtype == np.float32 and 0 <= p.min() <= p.max() <= 1,
          path, "invalid probabilities")
    mask = p > .5
    tp = (mask & y).sum((1, 2))
    fp, fn = mask.sum((1, 2))-tp, y.sum((1, 2))-tp
    counts = np.column_stack((tp, fp, fn, 224**2-tp-fp-fn))
    check(recorded.dtype.kind in "iu" and np.array_equal(counts, recorded), path, "pixel counts")
    f1 = [2*t/(2*t+f+m) if t+f+m else 1. for t, f, m, _ in counts.tolist()]
    return math.fsum(f1)/len(f1), counts.sum(0).tolist()


def weight_hashes(state):
    shared, full = hashlib.sha256(), hashlib.sha256()
    for name, v in state.items():
        raw = v.numpy().tobytes()
        full.update(raw)
        if not name.startswith("support."):
            shared.update(raw)
    return shared.hexdigest(), full.hexdigest()


@lru_cache(None)
def reference(arch, seed, aux):
    # Rebuild on the same CPU and PyTorch release as the three training lanes.
    torch.manual_seed(seed)
    net = Net(4 if aux else 0) if arch == "res" else build(arch, aux)
    state = net.state_dict()
    schema = {k: (v.shape, v.dtype) for k, v in state.items()}
    params = {k: v.shape for k, v in net.named_parameters()}
    return weight_hashes(state), schema, params, sum(v.numel() for v in net.parameters())


def checkpoint(path, arch, seed, aux, steps, rng_state):
    expected, schema, params, _ = reference(arch, seed, aux)
    initial = torch.load(path/"initial.pt", map_location="cpu", weights_only=True)
    check({k: (v.shape, v.dtype) for k, v in initial.items()} == schema, path, "initial schema")
    check(weight_hashes(initial) == expected, path, "seeded initial tensors")
    del initial
    ck = torch.load(path/"last.pt", map_location="cpu", weights_only=True)
    check((ck["seed"], ck["steps"]) == (seed, steps), path, "checkpoint identity")
    weights = ck["weights"]
    check({k: (v.shape, v.dtype) for k, v in weights.items()} == schema, path, "terminal schema")
    for name, v in weights.items():
        check(np.isfinite(v.numpy()).all(), path, name, "nonfinite weights")
        if name.endswith("num_batches_tracked"):
            check(v.item() == steps, path, name, "batch counter")
    opt = ck["adam"]
    group, = opt["param_groups"]
    check(group["params"] == list(range(len(params))) and set(opt["state"]) == set(group["params"]),
          path, "Adam parameter IDs")
    check(abs(group["lr"]-1e-5) < 1e-14 and group["weight_decay"] == .0001 and group["fused"],
          path, "Adam settings")
    for k, shape in enumerate(params.values()):
        state = opt["state"][k]
        check(state["step"].item() == steps, path, k, "Adam step")
        for name in ("exp_avg", "exp_avg_sq"):
            t = state[name]
            check(t.shape == shape and np.isfinite(t.numpy()).all(), path, k, name)
    check(ck["numpy_rng"] == rng_state, path, "NumPy state after order and augmentation")
    check(ck["python_rng"] == random.Random(seed).getstate(), path, "Python state")
    check(torch.equal(ck["cpu_rng"], torch.Generator().manual_seed(seed).get_state()), path, "CPU state")
    cuda = ck["gpu_rng"].numpy()
    check(cuda.dtype == np.uint8 and cuda.shape == (16,), path, "CUDA RNG format")
    saved_seed, offset = struct.unpack("<QQ", cuda.tobytes())
    check(saved_seed == seed and offset % 4 == 0 and (offset > 0) == (arch == "mit"),
          path, "CUDA RNG seed/offset", saved_seed, offset)
    return dict(cpu_rng=digest(ck["cpu_rng"].numpy()), gpu_rng=digest(cuda), gpu_offset=offset,
                numpy_rng=hashlib.sha256(json.dumps(rng_state, sort_keys=True).encode()).hexdigest(),
                python_rng=hashlib.sha256(repr(ck["python_rng"]).encode()).hexdigest())


def stamp(p):
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def verify_one(path, job, lane, val, previous):
    arch, ds, seed, arm = job
    steps = 1440 if arch == "long" else 720
    net = "res" if arch == "long" else arch
    ids, y, _ = val
    files = FILES | ({"phases.npy"} if arm == "Rnd" else set())
    complete = path / "complete.json"
    check({f.name for f in path.iterdir() if f.is_file()} == files | {complete.name}, path, "file set")
    signature = {name: stamp(path/name) for name in sorted(files | {complete.name})}
    ref = read(complete)
    complete_sha = sha(complete)
    check((ref["run"], ref["ds"], ref["arm"], ref["seed"], ref["steps"]) ==
          (path.name, ds, arm, seed, steps), path, "identity")
    check(set(ref["files"]) == files, path, "file list")
    hit = (previous.get("signature") == signature and previous.get("complete_sha") == complete_sha
           and previous.get("files") == ref["files"])
    if not hit:
        for f in files:
            check(sha(path/f) == ref["files"][f], path, f, "file SHA")
    pair, rng_state = sampling(path, SPLITS[ds][0], seed, steps, arm)
    (common, initial), _, _, count = reference(net, seed, arm != "B")
    check((common, pair, count) == (ref["common"], ref["order"], ref["params"]), path, "pairing")
    rng = previous["rng"] if hit else checkpoint(path, net, seed, arm != "B", steps, rng_state)
    end, elapsed = history(path/"history.jsonl", steps)
    score, counts = prediction(path/"pred.npz", ids, y)
    error = max(abs(score-end), abs(score-ref["terminal_val"]))
    check(error < 1e-12 and math.isfinite(ref["terminal_val"]), path, "terminal F1", error)
    check(ref["seconds"] >= elapsed and ref["peak_bytes"] > 0, path, "runtime fields")
    check(all(stamp(path/k) == v for k, v in signature.items()), path, "file changed during audit")
    row = dict(run=path.name, lane=lane, arch=arch, dataset=ds, seed=seed, arm=arm, steps=steps,
               params=count, images=len(ids), terminal_val=score, TP=counts[0], FP=counts[1],
               FN=counts[2], TN=counts[3], common=common, initial_tensors=initial, order=pair,
               initial_sha=ref["files"]["initial.pt"], last_sha=ref["files"]["last.pt"],
               pred_sha=ref["files"]["pred.npz"], order_sha=ref["files"]["order.npz"],
               phases_sha=ref["files"].get("phases.npy", ""), **rng)
    detail = dict(signature=signature, complete_sha=complete_sha, files=ref["files"], rng=rng,
                  validation_error=error)
    return row, detail, hit


def audit(root, partial=False, fresh=False):
    torch.set_num_threads(2)
    jobs = scheduled()
    names = {run_name(t) for t in jobs}
    orbit = {f"orbit_{ds}_{a}_{s}" for ds in SPLITS for a in ("A", "O") for s in range(1240, 1243)}
    check({d.name for d in (root/"runs").iterdir() if d.is_dir()} <= names | orbit, "unplanned run folders")
    inputs = {ds: data(root, ds) for ds in SPLITS}
    source = {k: sha(root/"code"/k) for k in ("model.py", "backbones.py", "queue_grid.py")}
    lanes = []
    for lane in range(3):
        plan = root/f"plan{lane}.json"
        envpath = root/f"environment{lane}.json"
        env = read(envpath)
        check(list(map(tuple, read(plan))) == jobs[lane::3], plan, "plan or lane order")
        check(all(env["source"][k] == h for k, h in source.items()), envpath, "training sources")
        status = root/"logs"/f"{lane}.exitcode"
        code = int(status.read_text().strip()) if status.exists() else None
        check(partial or code in (0, None), lane, "exit code", code)
        lanes.append(dict(lane=lane, plan_sha=sha(plan), environment_sha=sha(envpath), exitcode=code))
    anchors = {}
    for ds in SPLITS:
        p = root.parent/"runs"/f"{ds}_J0_1240"/"complete.json"
        record = read(p)
        check(record["run"] == p.parent.name and record["order"] == schedule(SPLITS[ds][0], 1240, 720)[2]
              and record["common"] == reference("res", 1240, True)[0][0], p, "archived residual pairing")
        anchors[ds] = dict(common=record["common"], order=record["order"], complete_sha=sha(p))
    context = dict(root=str(root), script=sha(Path(__file__)), sources=source,
                   torch=str(torch.__version__), numpy=np.__version__,
                   data={d: v[2] for d, v in inputs.items()})
    output = root/"audit_fits.json"
    prior = read(output) if output.exists() and not fresh else {}
    previous = prior.get("records", {}) if prior.get("context") == context else {}
    rows, records, pending, reused = [], {}, [], 0
    pairing, all_orders, cuda_states = {}, {}, {}
    for i, job in enumerate(jobs):
        arch, ds, seed, arm = job
        name = run_name(job)
        path = root/"runs"/name
        if not (path/"complete.json").is_file():
            pending.append(name)
            continue
        row, detail, hit = verify_one(path, job, i%3, inputs[ds], previous.get(name, {}))
        key = arch, ds, seed
        pair = row["common"], row["order"], row["gpu_rng"]
        check(pairing.setdefault(key, pair) == pair, name, "paired block")
        order_key = ds, seed, row["steps"]
        check(all_orders.setdefault(order_key, row["order"]) == row["order"], name, "paired order")
        check(cuda_states.setdefault((arch, seed), row["gpu_rng"]) == row["gpu_rng"], name, "CUDA state")
        records[name] = detail
        rows.append(row)
        reused += int(hit)
        if len(rows) % 10 == 0:
            print("verified", len(rows), "cached", reused, flush=True)
    check(partial or not pending, "missing completed runs", pending)
    if not pending:
        check(len(rows) == 114 and len(pairing) == 14, "unexpected paired block count")
    table = root/"tables"/"fits.csv"
    table.parent.mkdir(exist_ok=True)
    temp = table.with_suffix(".writing")
    with temp.open("w", encoding="utf-8", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temp.replace(table)
    report = dict(passed=not partial and not pending, partial=partial, planned=len(jobs), runs=len(rows),
                  pending=pending, paired_blocks=len(pairing), cached=reused,
                  steps=sum(v["steps"] for v in rows),
                  validation_points=sum(v["steps"]//30 for v in rows),
                  validation_predictions=sum(v["images"] for v in rows),
                  max_validation_F1_difference=max((r["validation_error"] for r in records.values()), default=None),
                  fits_sha=sha(table), context=context, lanes=lanes, archived_anchors=anchors,
                  records=records)
    temp = output.with_suffix(".writing")
    temp.write_text(json.dumps(report, indent=1, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(output)
    print("PARTIAL" if partial else "PASS", "verified", len(rows), "pending", len(pending),
          "cached", reused, "max F1 error", report["max_validation_F1_difference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    audit(args.root.resolve(), args.partial, args.fresh)

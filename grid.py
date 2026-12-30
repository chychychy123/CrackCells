"""Recover training origins on validation data or compute test S, Q and T."""
import argparse
import json
from pathlib import Path
import numpy as np

from phase_metrics import groups, arm_bins, contrast, summary, occupancy
from prepare import read, SIZES


def load(folder, ids, name="pred"):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids):
            raise ValueError(f"Image order differs in {folder}")
        return z["prob"]


def movement(folder, y, ids):
    p = load(folder, ids)
    region = np.s_[:,8:216,8:216]
    reached = y
    dist = np.zeros_like(y, dtype=np.uint8)
    for i in range(1,4):
        padded = np.pad(reached, ((0,0),(1,1),(1,1)))
        nxt = np.logical_or.reduce([padded[:,j:j+224,k:k+224] for j,k in np.ndindex(3,3)])
        dist[nxt & ~reached] = i
        reached = nxt
    padded = np.pad(y, ((0,0),(1,1),(1,1)))
    accum = np.zeros((2,6,3), dtype=float)
    flips = []
    for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
        t = padded[:,1-dy:225-dy,1-dx:225-dx]
        aligned = np.s_[:,8+dy:216+dy,8+dx:216+dx]
        q = load(folder, ids, f"shift_{dy}_{dx}")[aligned]
        delta = q.astype(float) - p[region]
        flips.append(float(((q>.5) != (p[region]>.5)).mean()))
        for j,u in enumerate([0,2]):
            before = occupancy(y,4,u,u)[region]
            after = occupancy(t,4,u,u)[aligned]
            take = (before != after) & (dist[region] > 0)
            # Even bins enter an occupied cell, odd bins exit one.
            index = 2*(dist[region][take].astype(int)-1) + before[take]
            for col,v in enumerate((None,delta[take],abs(delta[take]))):
                accum[j,:,col] += np.bincount(index, weights=v, minlength=6)
    if (accum[:,:,0] == 0).any():
        raise ValueError("An event bin has no observations")
    s = accum[:,:,1] / accum[:,:,0]
    return dict(S=(100*(s[:,1::2]-s[:,::2]).sum(1)/6).tolist(),
                Q=(100*(accum[:,:,2]/accum[:,:,0]).mean(1)).tolist(),
                counts=accum[:,:,0].astype(int).tolist(), flip_pct=100*np.mean(flips))


def score(root, ds, split, cache):
    _, y, ids = read(ds, cache, split)
    arms = ["J0","D0","J2","D2"] + (["B"] if split == "val" else [])
    shared = set()
    for arm in arms:
        info = json.loads((root/arm/"metrics.json").read_text())
        tr = info["training"]
        expected = {"B":"base", "J":"crackcells", "D":"distance"}[arm[0]]
        if (info["dataset"] != ds or tr["dataset"] != ds or info["split"] != split
                or tr["protocol"] != "fixed" or tr["method"] != expected
                or tr["origin"] != int(arm[1:] or 0) or tr["width"] != 4):
            raise ValueError(f"Unexpected evaluation in {arm}")
        shared.add((tr["seed"],tr["common"],tr["order"],info["step"],info["fp32"]))
    if len(shared) != 1:
        raise ValueError("Unpaired models or incompatible settings")
    if split == "test":
        scores = {k:movement(root/k,y,ids) for k in arms}
        w = np.array([np.subtract(scores["J"+t]["S"],scores["D"+t]["S"]) for t in "02"])
        return dict(count_at=[0,2], scores=scores, W_pp=w.tolist(),
                    T_pp=float((w[0,0]-w[0,1]+w[1,1]-w[1,0])/2))
    target = int((load(root/"B",ids)[y]>.5).sum())
    if target == 0:
        raise ValueError("No Base true positives. Matched recall undefined.")
    near,labels,pop,rho = groups(y,4)
    b = {a:arm_bins(load(root/a,ids),y,4,near,labels,target)[0] for a in arms[:4]}
    result = {}
    for metric in ("T","R"):
        vals = [contrast(b["J"+t][metric], b["D"+t][metric], pop, rho)[0] for t in "02"]
        result["matched" if metric=="T" else "rank"] = dict(
            summary(*vals,4,(2,2)), profiles_pp=np.array(vals).reshape(2,4,4).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SIZES, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=["val","test"], default="val")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args()
    result = score(args.root,args.dataset,args.split,args.cache)
    print(json.dumps(result,indent=2,allow_nan=False))

"""Evaluate a trained model on one split, optionally with four translations."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from engine import predict, restore, setup, write
from phase_metrics import validation_scores
from prepare import SIZES, read, sha
from shiftstats import describe


def run(a):
    device = setup(a.device, a.fp32)
    net, cfg, step = restore(a.checkpoint, device)
    ds = a.dataset or cfg["dataset"]
    x, y, ids = read(ds, a.cache, a.split)
    a.out.mkdir(parents=True, exist_ok=False)
    fp32 = a.fp32 or cfg["fp32"]
    p = predict(net, x, device, fp32, cfg["batch"])
    stats = describe(p, y)
    stats["IoU"] = stats["TP"] / (stats["TP"] + stats["FP"] + stats["FN"]).clip(min=1)
    stats["IoU"][~y.any((1,2)) & ~(p > .5).any((1,2))] = 1
    with (a.out/"images.csv").open("w", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", *stats])
        wr.writerows(zip(ids, *stats.values()))
    masks = a.out / "masks"
    masks.mkdir()
    for key, mask in zip(ids, p > .5):
        Image.fromarray(mask.astype("uint8") * 255).save(masks / f"{key}.png")
    np.savez_compressed(a.out / "pred.npz", prob=p, ids=ids)
    if a.shifts:
        border = np.pad(x, ((0,0),(1,1),(1,1)), mode="edge")
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            t = border[:, 1-dy:225-dy, 1-dx:225-dx].copy()
            q = predict(net, t, device, fp32, cfg["batch"])
            np.savez_compressed(a.out/f"shift_{dy}_{dx}.npz", prob=q, ids=ids)
    report = {k: float(stats[k].mean()) for k in ["F1","IoU","P","R","clDice"]}
    report.update(AP=float(validation_scores(p, y)[1]), n=len(ids), dataset=ds,
                  split=a.split, step=step, training=cfg, shifts=a.shifts,
                  checkpoint=str(a.checkpoint), model_sha256=sha(a.checkpoint.read_bytes()),
                  device=a.device, fp32=fp32 or a.device=="cpu")
    write(a.out/"metrics.json", report)
    print({k: report[k] for k in ["F1","IoU","AP","clDice","n","step"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dataset", choices=SIZES, help="Override only for transfer evaluation")
    p.add_argument("--split", choices=["val","test"], default="val")
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--shifts", action="store_true")
    run(p.parse_args())

"""CrackCells: one training run, validation only. No dataset downloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from engine import amp, f1, initial_hash, predict, schedule, setup, write
from model import Net, criterion, evidence
from objectives import MODES, make_masks, objective
from prepare import SIZES, read


def train(a):
    device = setup(a.device, a.fp32)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    net = Net(MODES[a.method])
    x, y, _ = read(a.dataset, a.cache, "train")
    vx, vy, _ = read(a.dataset, a.cache, "val")
    bs = a.batch
    order, aug = schedule(len(x), a.seed, a.steps, bs)
    offsets = np.random.default_rng(200000 + a.seed).integers(0, 4, (a.steps, bs, 2))
    config = dict(vars(a), cache=str(a.cache), out=str(a.out), torch=str(torch.__version__),
                  numpy=np.__version__, common=initial_hash(net),
                  order=hashlib.sha256(order.tobytes() + aug.tobytes()).hexdigest())
    dest = a.out
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "config.json", config)
    np.savez(dest / "order.npz", order=order, dihedral=aug,
             **({"origins": offsets} if a.method == "random" else {}))
    net.to(device, memory_format=torch.channels_last)
    x = evidence(torch.from_numpy(x).to(device).float().unsqueeze(1) / 255, 0)
    labels = torch.from_numpy(y).to(device).float().unsqueeze(1)
    arr = torch.cat([x, labels], 1).flatten(2)
    base = torch.arange(224**2, device=device).reshape(224, 224)
    transforms = torch.stack([torch.rot90(t, r, (0, 1)).flatten()
                              for t in (base, base.flip(1)) for r in range(4)])
    # The fixed 0 and 2 grids are invariant under the eight square symmetries.
    # Use the archived precomputed map and its original integer denominator.
    cached = (a.protocol == "fixed" and a.method in ("crackcells", "distance")
              and a.width == 4 and a.origin in (0, 2))
    if cached:
        hard, soft, mass = make_masks(y, a.origin)
        wm = torch.from_numpy(soft if a.method == "distance" else hard).to(device).flatten(1)
        denom = torch.from_numpy(mass).to(device).float()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4,
                            fused=device.type == "cuda")
    indices, codes = torch.from_numpy(order).to(device), torch.from_numpy(aug).to(device)
    best, best_step = -1, None
    start = time.monotonic()
    with (dest / "history.jsonl").open("x", encoding="utf8") as log:
        for j in range(a.steps):
            net.train()
            lr = 1e-5 + .5 * (.001 - 1e-5) * (1 + math.cos(math.pi*j / max(a.steps-1, 1)))
            opt.param_groups[0]["lr"] = lr
            ix, perm = indices[j], transforms[codes[j]]
            data = arr[ix].gather(2, perm.unsqueeze(1).expand(-1, 4, -1)).reshape(bs, 4, 224, 224)
            inputs = data[:, :3].contiguous(memory_format=torch.channels_last)
            target = data[:, 3:]
            opt.zero_grad(set_to_none=True)
            with amp(device, a.fp32):
                out = net(inputs)
            if cached:
                z, q, _ = out
                weight = wm[ix].gather(1, perm).reshape_as(target)
                bce = F.binary_cross_entropy_with_logits(z, target, reduction="none")
                loss = criterion((z, q, None), target) + .5 * (
                    (bce * weight).sum((2, 3)) / denom[ix].clamp_min(1)).mean()
            else:
                loss = objective(out, target, a.method, a.origin, offsets[j], a.width)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {j+1}")
            loss.backward()
            opt.step()
            step = j + 1
            row = dict(step=step, lr=lr, loss=loss.item())
            if step % 30 == 0 or step == a.steps:
                val = float(f1(predict(net, vx, device, a.fp32, bs), vy))
                if val > best:
                    best, best_step = val, step
                if (a.protocol == "selected" and step == best_step) or (
                        a.protocol == "fixed" and step == a.steps):
                    tmp = dest / "model.tmp"
                    torch.save(dict(config=config, weights=net.state_dict(), step=step), tmp)
                    tmp.replace(dest / "model.pt")
                row.update(val_f1=val, best_step=best_step, seconds=time.monotonic()-start)
                print(row, flush=True)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
    write(dest / "completed.json", dict(best_step=best_step, best_val_f1=best,
          exported_step=best_step if a.protocol == "selected" else a.steps,
          sha256=hashlib.sha256((dest/"model.pt").read_bytes()).hexdigest()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=SIZES)
    p.add_argument("--method", choices=MODES, default="crackcells")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--protocol", choices=["selected", "fixed"], default="selected")
    p.add_argument("--origin", type=int, default=0, help="LPR row and column offset")
    p.add_argument("--width", type=int, choices=[2, 3, 4, 5, 8], default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=720)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    if min(args.batch, args.steps) < 1 or not 0 <= args.origin < args.width:
        p.error("Check steps, batch size and grid origin.")
    if args.method not in ["crackcells","distance"] and (args.origin or args.width != 4):
        p.error("Custom LPR grids require crackcells or distance.")
    train(args)

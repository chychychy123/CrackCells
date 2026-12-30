"""CPU-only integrity checks. No training, download or test images."""
import csv
import hashlib
import argparse

import numpy as np
import torch

from engine import initial_hash, schedule
from model import Net, criterion
from objectives import objective, make_masks, weights
from prepare import ROOT, SIZES


def check(strict=False):
    torch.set_num_threads(2)
    with (ROOT/"paper/evidence/paired_ids.csv").open(newline="") as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 18
    hashes = {}
    different = set()
    for row in pairs:
        seed = int(row["seed"])
        if seed not in hashes:
            torch.manual_seed(seed)
            net = Net(4)
            hashes[seed] = initial_hash(net)
            torch.manual_seed(seed)
            base = Net(0)
            assert initial_hash(base) == hashes[seed]
            assert sum(t.numel() for t in base.parameters()) == 14241281
            assert sum(t.numel() for t in net.support.parameters()) == 65
        if hashes[seed] != row["common"]:
            different.add(seed)
        order, aug = schedule(SIZES[row["ds"]][0], seed, 720, 16)
        assert hashlib.sha256(order.tobytes()+aug.tobytes()).hexdigest() == row["order"]
    print("All 18 archived sample-order hashes and within-build Base/COP initialization pairs match.")
    if different:
        print("WARNING: common initial tensor bytes differ from archive for seeds",
              sorted(different), "on PyTorch", torch.__version__)
    else:
        print("Archived initial weights match byte for byte.")
    x = torch.randn(2,3,224,224)
    with torch.inference_mode():
        out = net.eval()(x)
        torch.testing.assert_close(out[0],base.eval()(x)[0])
    y = torch.zeros(2,1,224,224)
    y[0,0,33:157,15] = 1
    y[0,0,0,0] = 1
    for origin in (0,2):
        m,w,n = make_masks(y[:,0].numpy().astype(bool),origin)
        for t,ref in [(False,m),(True,w)]:
            a = weights(y,4,origin,origin,t)
            np.testing.assert_allclose(a[:,0].numpy(),ref,atol=1e-6)
            np.testing.assert_allclose(a.sum((1,2,3)).numpy(),n,atol=.001)
    for method in ("crackcells","distance","random"):
        loss = objective(out,y,method,0,[(0,0)]*len(y))
        assert torch.isfinite(loss)
        if method != "distance":
            torch.testing.assert_close(loss, criterion(out,y))
    print("Deployment parity, parameter counts, empty masks and band mass passed.")
    if different and strict:
        raise SystemExit("Strict historical initialization check failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Require archived weight hashes too")
    check(parser.parse_args().strict)

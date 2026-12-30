"""CPU integration test on generated arrays only. No impact on published scores."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from engine import restore
from evaluate import run
from grid import score
from prepare import ROOT, SIZES, sha
from train import train


def test_pipeline():
    ds = "CrackForest"
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        old = SIZES[ds]
        SIZES[ds] = (2, 2, 2)
        try:
            rng = np.random.default_rng(7)
            x = rng.integers(0, 256, (6,224,224), dtype=np.uint8)
            y = rng.random(x.shape) < .024
            np.savez(dest/(ds+".npz"), x=x, y=y, ids=list("abcdef"),
                     split=np.repeat(["train","val","test"],2),
                     manifest=sha((ROOT/"splits"/(ds+".csv")).read_bytes()))
            common = dict(device="cpu", fp32=True, dataset=ds, cache=dest)
            for k,method in [("B","base"),("J0","crackcells"),("D0","distance"),
                             ("J2","crackcells"),("D2","distance"),("R","random"),
                             ("P","cop"),("L","lpr"),("C","crackcells"),("S","product")]:
                path = dest/k
                train(Namespace(**common, method=method, out=path, seed=1240,
                                steps=1, batch=2, width=4, origin=2 if k.endswith("2") else 0,
                                protocol="fixed" if k in ["B","J0","D0","J2","D2","R"] else "selected"))
                checkpoint = path/"model.pt"
                model,_,step = restore(checkpoint, torch.device("cpu"))
                assert step == 1 and (model.support is None) == (k != "S")
                if k in ["B","J0","D0","J2","D2"]:
                    for part in ["val","test"]:
                        run(Namespace(**common, checkpoint=checkpoint, out=dest/part/k,
                                      split=part, shifts=part=="test"))
                checkpoint.unlink()
            assert np.isfinite(score(dest/"test", ds,"test", dest)["T_pp"])
            assert np.isfinite(score(dest/"val", ds,"val", dest)["rank"]["H"])
        finally:
            SIZES[ds] = old
    print("Synthetic end-to-end checks passed.")


if __name__ == "__main__":
    test_pipeline()

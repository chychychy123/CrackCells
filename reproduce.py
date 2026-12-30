"""Print commands by default. --run executes sequentially on the visible device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from prepare import SIZES, sha

ROOT = Path(__file__).resolve().parent
SELECTED = {"B":"base", "P":"cop", "L":"lpr", "C":"crackcells"}
FIXED = {"B":"base", "P":"cop", "J0":"crackcells", "D0":"distance",
         "J2":"crackcells", "D2":"distance", "Rnd":"random"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["main", "grid", "long"])
    parser.add_argument("--dataset", choices=SIZES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    def call(script, *cmd):
        command = [sys.executable, str(ROOT/script)] + list(map(str, cmd))
        print(subprocess.list2cmdline(command), flush=True)
        if args.run:
            subprocess.run(command, check=True)

    main_table = args.suite == "main"
    steps = 1440 if args.suite == "long" else 720
    protocol = "selected" if main_table else "fixed"
    methods = SELECTED if main_table else (FIXED if steps == 720 else
                                          {k:FIXED[k] for k in ("B","J0","D0")})
    jobs = []
    for ds in ([args.dataset] if args.dataset else SIZES):
        seeds = range(1234,1240) if main_table else range(1240,1243)
        if steps == 1440 and ds != "CrackTree260":
            seeds = [1240]
        for seed in seeds:
            if args.seed is not None and args.seed != seed:
                continue
            group = args.root / args.suite / ds / str(seed)
            for key, method in methods.items():
                jobs.append((group,ds,seed,key,method))
    if not jobs:
        parser.error("No paper run for these options")
    for group,ds,seed,key,method in jobs:
        path = group/"models"/key
        if args.run and path.exists():
            cfg = json.loads((path/"config.json").read_text())
            done = json.loads((path/"completed.json").read_text())
            expected = dict(dataset=ds,seed=seed,method=method,steps=steps,protocol=protocol,
                            batch=16,origin=2 if key.endswith("2") else 0,width=4,
                            device="cuda",fp32=False)
            if any(cfg[k] != v for k,v in expected.items()) or sha((path/"model.pt").read_bytes()) != done["sha256"]:
                raise ValueError(f"Cannot reuse {path}")
            continue
        call("train.py","--cache",args.cache,"--dataset",ds,"--seed",seed,"--method",method,
             "--steps",steps,"--protocol",protocol,"--origin",2 if key.endswith("2") else 0,
             "--out",path)
    # Freeze every model in the requested set before the first test evaluation.
    for group,ds,seed,key,_ in jobs:
        path = group/"models"/key
        for part in (["val","test"] if args.suite=="grid" else ["test"]):
            dest = group/part/key
            if args.run and dest.exists():
                old = json.loads((dest/"metrics.json").read_text())
                done = json.loads((path/"completed.json").read_text())
                if (old.get("model_sha256") != done["sha256"] or old["split"] != part
                        or old["dataset"] != ds or not (dest/"pred.npz").is_file()):
                    raise ValueError(f"Cannot reuse {dest}")
                continue
            shifted = part=="test" and not main_table
            call("evaluate.py","--cache",args.cache,"--checkpoint",path/"model.pt",
                 "--split",part,"--out",dest,*(["--shifts"] if shifted else []))
    if args.suite == "grid":
        for group,ds in dict.fromkeys((g,d) for g,d,*_ in jobs):
            for part in ["val","test"]:
                call("grid.py","--root",group/part,"--cache",args.cache,"--dataset",ds,"--split",part)
    if args.run:
        for ds in dict.fromkeys(d for _,d,*_ in jobs):
            for key in methods:
                rr = [json.loads((g/"test"/k/"metrics.json").read_text())
                      for g,d,_,k,_ in jobs if d==ds and k==key]
                print(ds, methods[key], key, "n_seeds",len(rr),
                      {m:round(100*sum(t[m] for t in rr)/len(rr),3) for m in ["F1","IoU","AP"]})


if __name__ == "__main__":
    main()
